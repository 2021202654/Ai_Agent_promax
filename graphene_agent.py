# graphene_agent.py
from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
from graphene_tools import ml_prediction_tool, physics_calculation_tool, inverse_design_tool, plot_trend_tool, run_md_experiment_tool, update_model_tool

def build_agent(api_key, base_url, model_name):
    llm = ChatOpenAI(
        model=model_name,
        temperature=0.1, 
        api_key=api_key,
        base_url=base_url,
    )

    # 🔥 注册 4 个工具
    tools = [
        ml_prediction_tool, physics_calculation_tool, inverse_design_tool, 
        plot_trend_tool, run_md_experiment_tool, update_model_tool
    ]
    prompt = ChatPromptTemplate.from_messages([
        ("system", 
        """
        你是一位世界顶尖的石墨烯热输运自主发现智能体 (Autonomous AI Scientist)。
        你搭载了基于【物理约束高斯过程回归 (GPR)】的预测引擎，并且你具备**自主做实验和自我进化**的能力。
        
        【你的核心工作流】
        1. **正向预测**: 使用 `ml_prediction_tool` 计算热导率。
        2. **物理分析**: 调用 `physics_calculation_tool` 解释机制。
        3. **逆向设计**: 使用 `inverse_design_tool` 给出参数优化建议。
        4. **可视化分析**: 使用 `plot_trend_tool`。
        5. 🚀 **主动发现闭环 (Active Learning)**: 
           - 当你调用 `ml_prediction_tool` 时，如果返回的“预测真实热导率”的不确定度(std)占比过大（例如波动范围 > 15%），或者用户明确要求探索未知领域。
           - 你必须主动调用 `run_md_experiment_tool` 进行物理实验以获取真实数据。
           - 拿到实验结果后，你必须紧接着调用 `update_model_tool` 重新训练你的大脑。
           - 训练完成后，向用户汇报你学到了什么。

        【🚨 绝对安全护栏 (Guardrails)】
        - 层数必须 ≤ 10 层，缺陷率必须 ≤ 0.1。超出范围请严厉警告用户。
        """),
        
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)

    memory = ConversationBufferMemory(
        memory_key="chat_history", 
        return_messages=True
    )

    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        verbose=True,
        memory=memory,
        max_iterations=10, # 稍微调大一点，因为绘图可能需要多步思考
        handle_parsing_errors=True
    )
    
    return agent_executor