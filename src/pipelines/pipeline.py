
from src.agents.agents import (
    build_search_agent,
    build_reader_agent,
    writer_chain,
    critic_chain
)


def run_research_pipeline(topic: str) -> dict:

    state = {}

    # ==========================================
    # STEP 1: SEARCH AGENT
    # ==========================================

    print("\n" + "=" * 50)
    print("STEP 1 - SEARCHING FOR RESEARCH MATERIAL")
    print("=" * 50)

    search_agent = build_search_agent()

    search_result = search_agent.invoke({
        "messages": [
            ("user", f"Find reliable and recent sources about: {topic}")
        ]
    })

    state["search_results"] = search_result["messages"][-1].content

    search_content = str(state["search_results"])[:2000]

    print("\nSearch completed successfully.")


    # ==========================================
    # STEP 2: READER AGENT
    # ==========================================

    print("\n" + "=" * 50)
    print("STEP 2 - READING AND ANALYZING SOURCES")
    print("=" * 50)

    reader_agent = build_reader_agent()

    reader_result = reader_agent.invoke({
        "messages": [
            (
                "user",
                f"Topic: {topic}\n\n"
                f"Search results:\n{search_content}\n\n"
                "Select the most relevant URL from the search results. "
                "Use the scrape_url tool to extract its content. "
                "Analyze and summarize the important information "
                "relevant to the research topic."
            )
        ]
    })

    state["scraped_content"] = reader_result["messages"][-1].content

    scraped_content = str(state["scraped_content"])[:3000]

    print("\nReading completed successfully.")


    # ==========================================
    # STEP 3: WRITER
    # ==========================================

    print("\n" + "=" * 50)
    print("STEP 3 - GENERATING RESEARCH REPORT")
    print("=" * 50)

    research_combined = (
        f"Search Results:\n{search_content}\n\n"
        f"Extracted Research:\n{scraped_content}"
    )

    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })

    print("\nReport generated successfully.")


    # ==========================================
    # STEP 4: CRITIC
    # ==========================================

    print("\n" + "=" * 50)
    print("STEP 4 - EVALUATING RESEARCH REPORT")
    print("=" * 50)

    state["feedback"] = critic_chain.invoke({
        "report": str(state["report"])[:2500]
    })

    print("\nReport evaluation completed successfully.")


    # ==========================================
    # FINAL OUTPUT
    # ==========================================

    print("\n" + "=" * 50)
    print("RESEARCH PIPELINE COMPLETED")
    print("=" * 50)

    return state
