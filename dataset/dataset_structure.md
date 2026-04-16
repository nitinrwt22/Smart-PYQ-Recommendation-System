# Structured Dataset Format for AI-based Exam Preparation System

## 1. CSV Format Structure
The proposed dataset is designed for Previous Year Questions (PYQs). It is structured in a simple, flat tabular format (CSV/Excel) to ensure easy integration into Machine Learning algorithms for classification, keyword extraction, and recommendation tasks.

### Schema Header
```cs
question,subject,topic,marks,year
```

### Column Descriptions & Types

1. **`question`** `(Text)`: The exact textual content of the question as it appeared in the exam paper. 
   - *Example*: `"Explain the time complexity of Quick Sort in the best, average, and worst-case scenarios."*
2. **`subject`** `(Categorical)`: The overarching academic domain or course name. It acts as the primary category filter. 
   - *Example*: `"Data Structures and Algorithms"`
3. **`topic`** `(Categorical)`: The specific sub-domain logically nested under the `subject`. High classification granularity is key here to identify a student's weak areas accurately. 
   - *Example*: `"Sorting Algorithms"`
4. **`marks`** `(Numeric/Integer)`: The numerical weight or potential score allocated for successfully answering the question. Useful for assessing length and depth expectations for your answer summarization task. 
   - *Example*: `10`
5. **`year`** `(Numeric/Integer)`: The academic year the exam was administered. Can be used for trend analysis or weighting older vs. newer questions.
   - *Example*: `2023`

---

## 2. Realistic Topic Categories (BTech CSE Subjects)
Below is a structured list of highly relevant BTech Computer Science & Engineering subjects clustered with standardized granular topics. These topics map to the `subject` and `topic` columns above.

### Data Structures and Algorithms (DSA)
- Arrays and Linked Lists
- Stacks and Queues
- Tree Data Structures (BST, AVL, B-Trees)
- Graph Algorithms (BFS, DFS, MST)
- Sorting and Searching Algorithms
- Dynamic Programming
- Greedy Algorithms

### Database Management Systems (DBMS)
- Relational Models & Relational Algebra
- SQL and Advanced Queries
- Entity-Relationship (ER) Modeling
- Normalization (1NF, 2NF, 3NF, BCNF)
- Transaction Management (ACID)
- Concurrency Control
- Recovery Management (Logging)

### Operating Systems (OS)
- Process Management and Scheduling
- Inter-Process Communication (IPC)
- Deadlocks (Detection, Avoidance)
- Memory Management & Paging
- Virtual Memory & Page Replacement
- File Systems
- Disk Scheduling Algorithms

### Computer Networks (CN)
- OSI & TCP/IP Reference Models
- Data Link Layer (Error Detection, MAC)
- Routing Algorithms (Distance Vector, Link State)
- IP Addressing (IPv4, IPv6, Subnetting)
- Transport Layer (TCP, UDP, Congestion Control)
- Application Layer (HTTP, DNS)

### Computer Organization & Architecture (COA)
- Instruction Set Architecture (CISC vs RISC)
- Addressing Modes
- Data Representation & Computer Arithmetic
- Memory Hierarchy (Cache)
- Instruction Pipelining and Hazards
- Input/Output Interfaces & DMA

### Theory of Computation (TOC)
- Finite Automata (DFA, NFA)
- Regular Expressions and Languages
- Context-Free Grammar (CFG) & Pushdown Automata
- Turing Machines
- Decidability and Undecidability

### Compiler Design
- Lexical Analysis
- Syntax Analysis / Parsing (LL, LR)
- Syntax Directed Translation
- Intermediate Code Generation
- Code Optimization
