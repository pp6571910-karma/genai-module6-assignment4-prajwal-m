# Task 3 Write-Up: Impact of Conversation Buffer Memory on Follow-Up Questions

Integrating conversation history (`chat_history`) into the LangChain LCEL HR chatbot noticeably improved answer accuracy and continuity on multi-turn follow-up questions compared to single-turn retrieval alone.

In real HR interactions, employees frequently ask short, elliptical follow-ups such as *"What about for contract employees?"* or *"Does that apply to contractors too?"* Without prior conversation context, a standalone query lacks the specific policy topic—such as annual leave allowance, paid parental leave tenure, or the annual learning stipend—causing retrieval or generation to drift or give an incomplete comparison.

By passing previous user and assistant turns via `chat_history` alongside context retrieved from ChromaDB (`nomic-embed-text` + `llama3` via Ollama), the bot resolves implicit references accurately across turns. For example, after establishing that full-time employees receive 18 days of annual leave and an Rs. 25,000 learning stipend, follow-up questions immediately clarify how contract employees are treated under those exact policies, producing clearer, context-aware responses without forcing the user to repeat earlier details.
