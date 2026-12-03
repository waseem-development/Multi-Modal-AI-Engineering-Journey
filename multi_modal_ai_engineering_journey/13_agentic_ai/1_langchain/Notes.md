# **Introduction to LangChain — Study Notes**


## **1. What is LangChain?**

**Definition:** LangChain is an open-source framework for developing applications powered by Large Language Models (LLMs).

It provides reusable components and tools that help developers build LLM applications without implementing everything from scratch.

For example, you can use LangChain to build:

- AI chatbots
- RAG applications
- AI agents
- Document question-answering systems
- AI-powered automation

### **LangChain packages**

LangChain supports two major programming ecosystems:

1. **Python:** `langchain`
2. **JavaScript/TypeScript:** `langchain` (JS/TS package)

You can build LLM applications using either ecosystem.

### **Core focus of LangChain**

LangChain focuses on two important principles:

**1. Composition**

Composition means combining smaller components to create a larger application.

For example:

```
User Input → Prompt → Chat Model → Output Parser → Response
```

Each component performs a specific task, but together they form an application.

**2. Modularity**

Modularity means dividing an application into smaller, independent, reusable components.

For example, you can replace Gemini with Claude orGPT without necessarily rewriting your entire application.

### **Key value additions**

**1. Modular Components**

LangChain provides reusable components such as:

- Chat Models
- Prompt Templates
- Output Parsers
- Retrievers
- Tools
- Runnables

**2. Use Cases (Common Ways to Combine Components)**

LangChain provides building blocks and integrations for common LLM application patterns, such as:

- Chat applications
- RAG (Retrieval-Augmented Generation)
- AI agents
- Document processing

## **2. Chat Models**

**Definition:** A Chat Model is an LLM interface that accepts messages or prompts and generates responses.

In your code:

```
model = ChatGoogleGenerativeAI(    model="gemini-3.1-flash-lite")
response = model.invoke("What is Python?")
```

Explanation:

| Code                     | Purpose                                                 |
| ------------------------ | ------------------------------------------------------- |
| `ChatGoogleGenerativeAI` | Connects LangChain to Google's Gemini API.              |
| `model`                  | Stores the configured model instance.                   |
| `.invoke()`              | Sends input to the model and gets a response.           |
| `response`               | Contains the model's response as an `AIMessage` object. |

**Remember:** Chat Model = The component responsible for generating AI responses.

Other examples include GPT and Claude models.

## **3. Message Types / Roles**

When working with chat models, messages can have different roles.

| Role     | Purpose                                        |
| -------- | ---------------------------------------------- |
| `system` | Defines the model's behavior and instructions. |
| `human`  | Contains the user's message or question.       |
| `ai`     | Contains the assistant's previous response.    |

Example:

```
messages = [    
("system", "You are a Python teacher. Use simple English."),    
("human", "What is a Python variable?")
]
response = model.invoke(messages)
```

Here:

- `system` tells the model how to behave.
- `human` provides the question.
- `model.invoke()` sends the messages to the LLM.

You can include previous `ai` messages to provide conversation history.

## **4. Output Parsers**

**Definition:** Output Parsers transform LLM responses into formats that applications can conveniently use.

When you invoke a Chat Model, it generally returns an `AIMessage` object rather than a plain string.

Example:

```
from langchain_core.output_parsers import StrOutputParser

# Invoke the model and receive an AIMessage object
response = model.invoke("Explain Python variables")

# Create a string output parser
parser = StrOutputParser()

# Extract plain text from the AIMessage
answer = parser.invoke(response)

# Print the generated answer
print(answer)

# Check the data type
print(type(answer))
```

Explanation:

| Component                 | Responsibility                        |
| ------------------------- | ------------------------------------- |
| `StrOutputParser()`       | Creates a string output parser.       |
| `parser.invoke(response)` | Extracts text from the AIMessage.     |
| `answer`                  | Stores the result as a Python string. |

Expected type:

```
<class 'str'>
```

### **Why do we need Output Parsers?**

LLMs can return responses in different formats. Applications often need those responses in a specific, usable format.

Examples:

- `StrOutputParser` → Plain text
- JSON output parsers → Structured JSON
- Other parsers → Other structured formats

**Remember:** Output Parser = Converts model responses into usable formats.

## **5. Runnables**

**Definition:** A Runnable is a LangChain interface that allows components to be executed individually or connected together into workflows.

Runnables commonly support methods such as:

- `.invoke()` — Execute with a single input.
- `.batch()` — Execute with multiple inputs.
- `.stream()` — Receive output incrementally.

### **RunnableLambda**

`RunnableLambda` converts an ordinary Python function into a LangChain Runnable.

Your example:

```

from langchain_core.runnables import RunnableLambda

# Define a normal Python function
def clean_quest(question):
    return question.strip().lower()

# Convert the function into a Runnable
cleaner = RunnableLambda(clean_quest)

# Execute the Runnable
result = cleaner.invoke(
    "      CAN I LEARN PYTHON                     ?              "
)

# Print the cleaned question
print(result)
```

Output:

```
can i learn python                     ?
```

### **Understanding the methods**

| Method             | Purpose                                                    |
| ------------------ | ---------------------------------------------------------- |
| `.strip()`         | Removes whitespace from the beginning and end of a string. |
| `.lower()`         | Converts all letters to lowercase.                         |
| `RunnableLambda()` | Wraps a Python function as a Runnable.                     |
| `.invoke()`        | Executes the Runnable.                                     |

**Important observation:** `.strip()` does not remove spaces between words or spaces before punctuation. It only removes whitespace at the beginning and end.

### **Why are Runnables useful?**

Because they allow different LangChain components to work together using a common interface.

For example:

```
User Input
    ↓
RunnableLambda (Clean Input)
    ↓
Chat Model (Generate Response)
    ↓
Output Parser (Extract Text)
    ↓
Final Answer
```

**Remember:** Runnable = A reusable executable building block in LangChain.

## **6. How everything connects**

This is the most important diagram from what you've studied so far.

**User Input**

"What is Python?"

**Runnable**

Processes or cleans the input

**Chat Model**

Gemini generates the response

**Output Parser**

Extracts the response as plain text

**Final Answer**

A regular Python string

## **7. Quick revision sheet**

| Concept        | One-line explanation                                       |
| -------------- | ---------------------------------------------------------- |
| LangChain      | Open-source framework for developing LLM applications.     |
| Composition    | Combining smaller components to build larger applications. |
| Modularity     | Dividing applications into reusable components.            |
| Chat Model     | Generates responses using an LLM.                          |
| System Message | Defines model behavior and instructions.                   |
| Human Message  | Represents the user's input.                               |
| AI Message     | Represents the assistant's response.                       |
| Output Parser  | Converts model output into a usable format.                |
| Runnable       | Common interface for executing and connecting components.  |
| RunnableLambda | Wraps a Python function as a Runnable.                     |
| `.invoke()`    | Executes a model or Runnable with an input.                |

## **8. What should you learn next?**

You've covered the foundations. Don't spend days repeating them.

I'd recommend this sequence:

1. **LCEL (LangChain Expression Language)**

   Learn how to connect Runnables using the `|` operator.
2. **Prompt Templates**

   Learn how to create reusable, dynamic prompts.
3. **Chains**

   Combine prompts, models and parsers into a pipeline.
4. **Conversation History**

   Make your chatbot remember previous messages.
5. **Tools and Tool Calling**

   Allow LLMs to interact with external functions and services.
