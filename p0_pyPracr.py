# dollars = [1,3,5,10,25,50,100]
# cent = []
# for i in dollars:
#     cent.append(i*100)
# print('cent = ' , cent)
# # method 2
# out = [d * 100 for d in dollars]
# print('out = ', out)

# print([item*2 for item in dollars[:4]])


# --- ADVANCED PRACTICE EXERCISES (Classes interacting with Classes) ---

# Exercise 1: Define a 'Message' class.
# Its __init__ should take 'role' (str) and 'content' (str) and save them as instance attributes.
# Your code here:
class Message():
    def __init__(self,role:str, content:str):
        self.role = role
        self.content = content


# Exercise 2: Define a 'ChatSession' class.
# Its __init__ should take no arguments (besides self). It should create 
# an instance attribute called 'messages' and set it to an empty list [].
# Your code here:
class ChatSession():
    def __init__(self):
        self.messages = []
        # Exercise 3: Inside 'ChatSession', add a method called 'add_message'.
        # It should take a 'message_obj' (which will be a Message instance) and append it to self.messages.
        # Your code here:

    def add_message(self, message_obj):
        self.messages.append(message_obj)
    
    def get_chat_history(self):
        combined_messages = []
        for m in self.messages:
            item = m.role.upper() + " : " + m.content.capitalize() + " \n"
            combined_messages.append(item)
        out = " ".join(combined_messages)
        return out

mes = Message('Me', 'Hello')
session = ChatSession()
session.add_message(mes)
print(session.get_chat_history())

            
             





# Exercise 4: Inside 'ChatSession', add a method called 'get_chat_history'.
# It should loop over self.messages, format each as "Role: Content", 
# and return a single string containing the full conversation joined by newlines (\n).
# Your code here:


# Exercise 5: Test it out! Create a ChatSession. Create two Message objects 
# (e.g., role="user", content="Hi!"). Add them to the session, then print get_chat_history().
# Your code here:
