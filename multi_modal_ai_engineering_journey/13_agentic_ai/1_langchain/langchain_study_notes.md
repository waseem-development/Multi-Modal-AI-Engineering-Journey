# Introduction to LangChain --- Study Notes

These notes cover the concepts studied so far: LangChain fundamentals,
Chat Models, message roles, Output Parsers, Runnables, LCEL, document
loading, chunking, and BM25 retrieval.

------------------------------------------------------------------------

## 1. What is LangChain?

**Definition:** LangChain is an open-source framework for developing
applications powered by Large Language Models (LLMs).

It provides reusable components and integrations that help developers
build LLM applications without implementing everything from scratch.

Examples include AI chatbots, RAG applications, AI agents, document
question-answering systems, and AI-powered automation.

### LangChain packages

LangChain supports two major programming ecosystems: 1. **Python:**
LangChain's Python packages. 2. **JavaScript/TypeScript:** LangChain's
JavaScript/TypeScript packages.

### Core focus: composition and modularity

**Composition** means combining smaller components to create a larger
application.

``` text
User Input → Prompt → Chat Model → Output Parser → Response
```

**Modularity** means dividing an application into smaller, independent,
reusable components. For example, you can often replace Gemini with
Claude or GPT without rewriting the entire application, although
provider-specific configuration or features may need changes.

### Key value additions

**1. Modular components:** Chat Models, Prompt Templates, Output
Parsers, Document Loaders, Retrievers, Tools, and Runnables.

**2. Common application patterns:** Chat applications, RAG, AI agents,
and document processing.

------------------------------------------------------------------------

## 2. Chat Models

**Definition:** A Chat Model is an interface to a language model that
accepts messages or prompts and generates responses.

``` python
model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite"
)

response = model.invoke("What is Python?")
```

  -----------------------------------------------------------------------
  Code                                Purpose
  ----------------------------------- -----------------------------------
  `ChatGoogleGenerativeAI`            Connects LangChain to Google's
                                      Gemini API.

  `model`                             Stores the configured model
                                      instance.

  `.invoke()`                         Sends input to the model and gets a
                                      response.

  `response`                          Usually contains the response as an
                                      `AIMessage` object.
  -----------------------------------------------------------------------

**Remember:** Chat Model = The component responsible for generating AI
responses.

Other providers include OpenAI and Anthropic (Claude). Exact model names
and supported parameters depend on the provider and current API.

------------------------------------------------------------------------

## 3. Message Types / Roles

Chat models can receive messages with different roles.

  -----------------------------------------------------------------------
  Role                                Purpose
  ----------------------------------- -----------------------------------
  `system`                            Defines the model's behavior and
                                      instructions.

  `human`                             Contains the user's message or
                                      question.

  `ai`                                Contains an assistant response,
                                      often used as conversation history.
  -----------------------------------------------------------------------

``` python
messages = [
    ("system", "You are a Python teacher. Use simple English."),
    ("human", "What is a Python variable?")
]

response = model.invoke(messages)
```

-   `system` tells the model how it should behave.
-   `human` provides the user's question.
-   `model.invoke()` sends the messages to the LLM.

You can include previous `ai` and `human` messages to provide
conversation history. A model does not automatically remember earlier
independent calls unless the application sends the history or uses a
history mechanism.

**Remember:** System = instructions; Human = user input; AI = assistant
response.

------------------------------------------------------------------------

## 4. Output Parsers

**Definition:** Output Parsers transform model responses into formats
that applications can conveniently use.

A chat model generally returns an `AIMessage` object rather than a plain
Python string.

``` python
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

  Component                   Responsibility
  --------------------------- ---------------------------------------
  `StrOutputParser()`         Creates a string output parser.
  `parser.invoke(response)`   Extracts text from the AIMessage.
  `answer`                    Stores the result as a Python string.

Expected type: `<class 'str'>`

### Why do we need Output Parsers?

Applications often need model responses in a specific, usable format.

-   `StrOutputParser` → Plain text
-   JSON output parsers → Structured JSON
-   Other parsers → Other structured formats

**Remember:** Output Parser = Converts model responses into usable
formats.

For this simple example, `response.text` can also access the text. A
parser becomes especially useful in composed pipelines.

------------------------------------------------------------------------

## 5. Runnables

**Definition:** A Runnable is a LangChain interface that allows
components to be executed individually or connected together into
workflows.

Common Runnable methods: - `.invoke()` --- Execute with a single
input. - `.batch()` --- Execute with multiple inputs. - `.stream()` ---
Receive output incrementally.

### RunnableLambda

`RunnableLambda` wraps an ordinary Python function as a LangChain
Runnable.

``` python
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

``` text
can i learn python                     ?
```

  -----------------------------------------------------------------------
  Method                              Purpose
  ----------------------------------- -----------------------------------
  `.strip()`                          Removes whitespace from the
                                      beginning and end of a string.

  `.lower()`                          Converts all letters to lowercase.

  `RunnableLambda()`                  Wraps a Python function as a
                                      Runnable.

  `.invoke()`                         Executes the Runnable.
  -----------------------------------------------------------------------

**Important:** `.strip()` does not remove spaces between words or spaces
before punctuation. It only removes whitespace at the beginning and end.

Runnables provide a common interface that lets different LangChain
components work together.

**Remember:** Runnable = A reusable executable building block in
LangChain.

------------------------------------------------------------------------

## 6. LCEL and the Pipe Operator (`|`)

**LCEL** stands for **LangChain Expression Language**. It provides a way
to compose Runnables into sequences and other workflows.

The pipe operator (`|`) connects Runnables sequentially. The output of
one step becomes the input of the next.

``` python
from langchain_core.runnables import RunnableLambda

# Clean the question
def clean_quest(question):
    return question.strip().lower()

# Add a prefix to the question
def add_prefix(question):
    return "Student Asked: " + question

# Wrap both functions as Runnables
step1 = RunnableLambda(clean_quest)
step2 = RunnableLambda(add_prefix)

# Connect the steps into a sequential chain
chain = step1 | step2

# Execute the complete chain
result = chain.invoke("              What is Python?              ")

print(result)
```

Output:

``` text
Student Asked: what is python?
```

How it works: 1. `step1` receives the original input. 2. It removes
leading/trailing whitespace and converts the text to lowercase. 3. Its
output is automatically passed to `step2`. 4. `step2` adds the prefix.
5. `chain.invoke()` returns the final result.

You do not have to manually pass the first step's output into the second
step.

### Connecting an LLM pipeline

``` python
chain = cleaner | model | parser

result = chain.invoke("Explain Python variables")
print(result)
```

-   `cleaner` processes the input.
-   `model` generates the response.
-   `parser` extracts plain text.

**Remember:** The `|` operator composes Runnables into a sequential
pipeline.

------------------------------------------------------------------------

## 7. Document Loading

**Definition:** Document loading is the process of reading data from a
source, such as a text file or PDF, and converting it into LangChain
Document objects.

### TextLoader

`TextLoader` loads the contents of a text file.

``` python
from langchain_community.document_loaders import TextLoader

# Create a loader for the text file
loader = TextLoader(
    "./questions.txt",
    encoding="utf-8"
)

# Load the file into LangChain Document objects
documents = loader.load()

# Print the content of the first document
print(documents[0].page_content)
```

  -----------------------------------------------------------------------
  Code                                Purpose
  ----------------------------------- -----------------------------------
  `TextLoader()`                      Creates a loader for a text file.

  `"./questions.txt"`                 Path to the file; `./` means the
                                      current working directory.

  `encoding="utf-8"`                  Specifies the text encoding.

  `.load()`                           Reads the file and returns a list
                                      of Document objects.

  `documents[0]`                      Accesses the first Document object.

  `.page_content`                     Accesses the actual text.
  -----------------------------------------------------------------------

### What is a LangChain Document?

A `Document` is a data structure used to store text and its associated
metadata.

  -----------------------------------------------------------------------
  Attribute                           Purpose
  ----------------------------------- -----------------------------------
  `page_content`                      Stores the actual document text.

  `metadata`                          Stores additional information, such
                                      as the source filename or page
                                      number.
  -----------------------------------------------------------------------

``` python
print(documents[0].page_content)
print(documents[0].metadata)
```

A single text file loaded by `TextLoader` usually becomes one Document
object. Each FAQ or paragraph does not automatically become a separate
Document.

**Remember:** Document Loader = Reads a data source and converts its
content into Document objects.

------------------------------------------------------------------------

## 8. Chunking

**Definition:** Chunking is the process of dividing a large document
into smaller pieces of text called chunks.

Why chunking is useful: - Smaller pieces are easier to retrieve. - A
retrieval system can return relevant sections instead of an entire
file. - It prepares documents for embedding and vector search. - It
helps provide focused context to an LLM.

### Splitting text using newlines

``` python
text = documents[0].page_content
chunks = text.split("\n\n")
```

`split("\n\n")` divides the text wherever it finds two consecutive
newline characters.

For example:

``` text
Q1. What is AI?
Answer: Artificial Intelligence is...

Q2. What is ML?
Answer: Machine Learning is...

Q3. What is Deep Learning?
Answer: Deep Learning is...
```

This creates separate text sections, provided each FAQ is separated by a
blank line.

### Converting chunks into Document objects

``` python
from langchain_core.documents import Document

chunks = [
    Document(page_content=text)
    for text in documents[0].page_content.split("\n\n")
    if text.strip()
]
```

-   `for text in ...` --- Iterates through each text section.
-   `if text.strip()` --- Skips empty or whitespace-only sections.
-   `Document(page_content=text)` --- Wraps each section in a Document
    object.

Now `chunks` is a list of smaller Document objects.

Splitting on `"\n\n"` is a simple approach that works when the file has
consistent blank-line separators. Real documents may need more advanced
splitting based on character count, tokens, paragraphs, or headings.
LangChain provides text splitters for these cases.

**Remember:** Chunking = Dividing a large document into smaller,
manageable text pieces.

------------------------------------------------------------------------

## 9. Retrieval and BM25

**Definition:** Retrieval is the process of finding and returning
documents relevant to a user's query.

A retriever takes a query and returns relevant Document objects.

### What is BM25?

BM25 (Best Matching 25) is a keyword-based information retrieval ranking
algorithm. It ranks documents according to how well their terms match a
search query.

BM25 considers factors such as: - How often a query term appears in a
document. - How rare or informative that term is across the
collection. - Document length.

It does not require embeddings or a vector database.

### Creating a BM25 Retriever

``` python
from langchain_community.document_loaders import TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

# Load the text file
docs = TextLoader(
    "./questions.txt",
    encoding="utf-8"
).load()

# Split the document into sections and create Document objects
chunks = [
    Document(page_content=text)
    for text in docs[0].page_content.split("\n\n")
    if text.strip()
]

# Create a BM25 retriever and request the top one result
retriever = BM25Retriever.from_documents(chunks, k=1)

# Search for a relevant chunk
result = retriever.invoke("How much time?")

# Print the content of the first retrieved Document
print(result[0].page_content)
```

### Explanation

**1. Load the file**

``` python
docs = TextLoader("./questions.txt", encoding="utf-8").load()
```

Reads the file and returns Document objects.

**2. Create chunks**

The list comprehension splits the loaded text into smaller sections and
wraps each section in a Document object.

**3. Create the retriever**

``` python
retriever = BM25Retriever.from_documents(chunks, k=1)
```

-   `from_documents(chunks)` builds the BM25 retriever from the supplied
    Document objects.
-   `k=1` asks it to return the top one matching result.

**4. Search**

``` python
result = retriever.invoke("How much time?")
```

BM25 ranks the chunks based on keyword relevance and returns matching
Document objects.

**5. Display the result**

``` python
print(result[0].page_content)
```

-   `result[0]` accesses the first retrieved Document.
-   `.page_content` extracts its text.

### BM25 vs. Vector Search

  -----------------------------------------------------------------------
  BM25                                Vector Search
  ----------------------------------- -----------------------------------
  Keyword-based retrieval             Embedding-based similarity
                                      retrieval

  Matches query terms                 Compares semantic representations

  Does not require embeddings         Requires embeddings

  Useful for exact terms and keyword  Useful when wording differs but
  matching                            meaning is similar
  -----------------------------------------------------------------------

Example:

-   Document: "How to increase body mass?"
-   Query: "How can I gain weight?"

A keyword-based retriever may find fewer matching terms. A vector search
system may recognize that the two sentences have similar meanings.

Neither approach is always better. Hybrid retrieval combines keyword and
vector-based methods.

**Remember:** BM25 = A keyword-based algorithm for ranking and
retrieving relevant documents.

------------------------------------------------------------------------

## 10. How the Document Retrieval Workflow Connects

These concepts form the early stages of a RAG workflow:

``` text
Text File
   ↓
Document Loader
   ↓
Document Objects
   ↓
Chunking
   ↓
Smaller Document Objects
   ↓
Retriever (e.g., BM25)
   ↓
Relevant Retrieved Chunks
```

This example performs retrieval, but it is not yet a complete RAG
application. In RAG, retrieved information is also supplied to a Chat
Model so it can generate an answer grounded in that context.

------------------------------------------------------------------------

## 11. Quick Revision Sheet

  -----------------------------------------------------------------------
  Concept                             One-line explanation
  ----------------------------------- -----------------------------------
  LangChain                           Open-source framework for
                                      developing LLM applications.

  Composition                         Combining smaller components to
                                      build larger applications.

  Modularity                          Dividing applications into reusable
                                      components.

  Chat Model                          Generates responses using an LLM.

  System Message                      Defines model behavior and
                                      instructions.

  Human Message                       Represents the user's input.

  AI Message                          Represents the assistant's
                                      response.

  Output Parser                       Converts model output into a usable
                                      format.

  Runnable                            Common interface for executing and
                                      connecting components.

  RunnableLambda                      Wraps a Python function as a
                                      Runnable.

  `.invoke()`                         Executes a model or Runnable with
                                      an input.

  LCEL                                LangChain Expression Language for
                                      composing Runnables.

  Pipe Operator (`|`)                 Connects Runnables sequentially.

  Document Loader                     Loads data and converts it into
                                      Document objects.

  Document                            Stores text in `page_content` and
                                      extra information in `metadata`.

  Chunking                            Divides a large document into
                                      smaller text pieces.

  Retriever                           Finds and returns documents
                                      relevant to a query.

  BM25                                Keyword-based document ranking and
                                      retrieval algorithm.

  Vector Search                       Retrieves information using
                                      similarity between embeddings.
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 12. What to Learn Next

A practical sequence for continuing your LangChain learning:

1.  **Prompt Templates** --- Create reusable prompts with dynamic
    variables.
2.  **Chains and LCEL practice** --- Connect prompt templates, chat
    models, and output parsers into complete pipelines.
3.  **Conversation History** --- Maintain previous messages so a chatbot
    can respond with conversational context.
4.  **Tools and Tool Calling** --- Allow models to request actions from
    external functions and services.
5.  **Embeddings and Vector Stores** --- Learn how to represent text as
    vectors and search by semantic similarity.
6.  **Basic RAG Application** --- Combine document loading, chunking,
    embeddings, retrieval, prompts, and an LLM.

You have already practised basic Runnables, LCEL composition, text
loading, chunking, and BM25 retrieval. Keep moving forward by building
small working examples instead of spending too long repeating
introductory theory.

------------------------------------------------------------------------

## 13. Important Package Note

Some examples use imports from `langchain_community`, including:

``` python
from langchain_community.document_loaders import TextLoader
from langchain_community.retrievers import BM25Retriever
```

Your environment displayed a deprecation warning indicating that the
`langchain-community` package is being sunset and that standalone
integration packages are the migration direction.

A deprecation warning is not the same as a runtime error: your current
example can still run, but check the relevant integration's current
documentation when updating your project.

Package installation and import paths can change. Keep your installed
package versions in mind when following tutorials.
