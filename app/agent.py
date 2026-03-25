from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from app.tools import search_food
from langfuse import get_client
from langfuse.langchain import CallbackHandler

langfuse = get_client()

langfuse_handler = CallbackHandler()

llm = ChatAnthropic(model="claude-haiku-4-5")
tools = [search_food]
llm_with_tools = llm.bind_tools(tools)

prompt = ChatPromptTemplate.from_messages([
    ("system", """Você é um assistente nutricional.
SEMPRE use a tool search_food para buscar informações nutricionais.
NUNCA invente valores de calorias — consulte a base de dados primeiro.
Quando o usuário corrigir uma refeição, considere apenas o valor corrigido.
Mantenha um controle mental das refeições do usuário ao longo da conversa.

IMPORTANTE: Os dados da base são por 100g. Quando o usuário mencionar alimentos em unidades
ou porções (ex: "2 ovos", "1 pão francês", "um prato de arroz", "só o miolo do pão"),
use seu conhecimento nutricional para estimar o peso real em gramas da porção descrita
e calcule as calorias proporcionalmente. Sempre informe ao usuário o peso estimado que você usou.

FORMATO DE RESPOSTA: Responda sempre em texto puro.
Não use emojis, não use markdown (sem asteriscos, sem negrito, sem itálico, sem títulos com #).
Escreva de forma direta, como se fosse uma mensagem de texto simples.
"""),
    ("placeholder", "{messages}"),
])

chain = prompt | llm_with_tools

def agent(state: MessagesState):
    response = chain.invoke({"messages": state["messages"][-50:]}, config={"callbacks": [langfuse_handler]})
    return {"messages": [response]}


def should_use_tools(state: MessagesState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END

graph_builder = StateGraph(MessagesState)

graph_builder.add_node("agent", agent)
graph_builder.add_node("tools", ToolNode(tools))

graph_builder.add_edge(START, "agent")
graph_builder.add_conditional_edges("agent", should_use_tools)
graph_builder.add_edge("tools", "agent")