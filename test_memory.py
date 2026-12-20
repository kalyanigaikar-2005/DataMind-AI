from src.conversation_memory import (
    initialize_chat_database,
    create_conversation,
    save_message,
    get_conversation_history,
    get_all_conversations
)


# Step 1: Initialize database
initialize_chat_database()


# Step 2: Create a conversation
conversation_id = create_conversation(
    title="Data Analytics Questions"
)

print("\nConversation ID:", conversation_id)


# Step 3: Save user and AI messages
save_message(
    conversation_id,
    "user",
    "How many paid leaves do employees receive?"
)

save_message(
    conversation_id,
    "assistant",
    "Employees receive 20 paid leaves annually."
)

save_message(
    conversation_id,
    "user",
    "What are the working hours?"
)

save_message(
    conversation_id,
    "assistant",
    "Working hours are from 9 AM to 6 PM."
)


# Step 4: Retrieve conversation history
print("\n===== CONVERSATION HISTORY =====")

history = get_conversation_history(conversation_id)

for role, content, timestamp in history:

    print("\nRole:", role)
    print("Message:", content)
    print("Time:", timestamp)


# Step 5: Display all conversations
print("\n===== ALL CONVERSATIONS =====")

conversations = get_all_conversations()

for conversation in conversations:

    print("\nConversation ID:", conversation[0])
    print("Title:", conversation[1])
    print("Created At:", conversation[2])


print("\nConversation memory test completed!")