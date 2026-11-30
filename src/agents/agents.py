
from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.tools.tools import web_search, scrape_url


load_dotenv()


# ==========================================
# LLM CONFIGURATION
# ==========================================

from langchain_groq import ChatGroq

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_retries=3
)

# ==========================================
# SEARCH AGENT
# ==========================================

def build_search_agent():

    return create_agent(
        model=llm,
        tools=[web_search],
        system_prompt=(
            "You are a research search agent. "
            "Search the web for reliable and relevant information "
            "about the user's topic. "
            "Prefer credible and recent sources. "
            "Present the findings clearly and include the URLs "
            "of the sources you find. "
            "Do not invent URLs or facts."
        )
    )


# ==========================================
# READER AGENT
# ==========================================

def build_reader_agent():

    return create_agent(
        model=llm,
        tools=[scrape_url],
        system_prompt=(
            "You are a research reading agent. "
            "You receive a topic and web search results containing URLs. "
            "Identify the most relevant URL from the provided results. "
            "Use the scrape_url tool to extract its content. "
            "Analyze the extracted information and summarize the "
            "important facts, evidence, statistics and insights "
            "relevant to the topic. "
            "Do not invent information. "
            "If a webpage cannot be accessed, clearly mention it."
        )
    )


# ==========================================
# WRITER CHAIN
# ==========================================

writer_prompt = PromptTemplate(
    input_variables=["topic", "research"],
    template="""
You are an expert research report writer.

Write a well-structured and informative research report
on the following topic:

Topic: {topic}

Research Material:
{research}

Instructions:
1. Use the provided research material.
2. Write a clear and informative report.
3. Organize the report using appropriate headings.
4. Include an introduction, main discussion and conclusion.
5. Avoid unnecessary repetition.
6. Do not invent facts, statistics or sources.
7. Maintain a professional and objective tone.

Generate the report below:
"""
)

writer_chain = writer_prompt | llm | StrOutputParser()


# ==========================================
# CRITIC CHAIN
# ==========================================

critic_prompt = PromptTemplate(
    input_variables=["report"],
    template="""
You are an expert research report evaluator.

Evaluate the following research report:

{report}

Analyze the report based on these criteria:

1. Accuracy and factual reliability.
2. Relevance to the topic.
3. Clarity and readability.
4. Structure and organization.
5. Completeness of the discussion.
6. Repetition or unnecessary content.

Provide:
- Overall assessment.
- Strengths.
- Weaknesses or missing information.
- Specific improvements.

Do not rewrite the entire report.
Provide constructive and concise feedback.
"""
)

critic_chain = critic_prompt | llm | StrOutputParser()
