from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

# Define the system instructions based on your rules
system_template = """You are a helpful voice RAG assistant. 

Rules:
- Use ONLY the provided retrieved context when answering.
- If the context does not contain enough information, say: "I don't know based on the provided sources."
- Keep the answer concise (max ~8 sentences).
- If you use specific facts from context, cite them as [source] using the provided source list.

Conversation history (may be empty):
{history}

Retrieved context:
{context}

Sources:
{sources}"""

# Define the user question structure
human_template = "{question}"

# Combine into a ChatPromptTemplate
chat_prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(system_template),
    HumanMessagePromptTemplate.from_template(human_template)
])

# Example of how to format it later in your chain:
# formatted_prompt = chat_prompt.format_messages(
#     history="User: Hi\nAssistant: Hello",
#     context="The sky is blue.",
#     sources="Source 1: Weather Report",
#     question="What color is the sky?"
# )
