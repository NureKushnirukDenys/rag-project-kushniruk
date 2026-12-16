# Лабораторна робота № 4. Розроблення RAG-системи. Алгоритми пошуку

**Дисципліна:** «Технології розробки гібридних систем штучного інтелекту»  
**Виконав:** ст. гр. ІПЗм-26-2 Кушнірук Денис  
**Перевірив:** асистент кафедри ПІ Дашенков Д. С.  
**Репозиторій:** <https://github.com/NureKushnirukDenys/rag-project-kushniruk> (тег `lab-4`)

---

## 1 Мета та постановка завдання

**Мета:** реалізувати повний цикл пошуку та генерації у RAG-системі SimpleWiki RAG Assistant з використанням безкоштовної локальної моделі генерації: щільний і розріджений пошук, їх злиття через Reciprocal Rank Fusion, промпт з інструкціями цитування, виклик моделі через Ollama та перевірку цитат на стику між моделлю та детермінованим кодом.

**Робочий простір:** репозиторій після ЛБ-3 (6 686 чанків у `data/processed/chunks.jsonl`, індекс Chroma, `tests/eval-set.jsonl` з 22 пар).

**Завдання:**
1. Щільний пошук top-K за індексом ЛБ-3.
2. Розріджений пошук BM25 над тим самим корпусом; порівняння на 3–5 прикладах.
3. Гібридний пошук RRF з k = 60.
4. Генерація: промпт з 3–5 чанками, виклик локальної моделі через бібліотеку `ollama`, цитування за номерами, відмова за недостатнього контексту.
5. Контракт: парсинг цитат, перевірка їх належності до знайдених чанків, визначена поведінка при порушенні.
6. Єдиний CLI-скрипт зі структурованим виходом у консоль або JSON; демонстрація на кількох запитах.

## 2 Стислі теоретичні відомості

**Щільний пошук** порівнює вектори запиту й чанків (all-MiniLM-L6-v2, 384 виміри, косинусна подібність, HNSW у Chroma). Добре знаходить перефразування, але може пропускати рідкісні точні терміни.

**BM25** оцінює чанк за частотою термів запиту з урахуванням їх рідкісності та довжини чанка:

$$\mathrm{score}(D,Q)=\sum_{t\in Q}\mathrm{IDF}(t)\cdot\frac{f(t,D)\,(k_1+1)}{f(t,D)+k_1\left(1-b+b\,\frac{|D|}{avgdl}\right)} \qquad (2.1)$$

$$\mathrm{IDF}(t)=\ln\frac{N-n(t)+0{,}5}{n(t)+0{,}5} \qquad (2.2)$$

де $f(t,D)$ — частота терма в чанку, $|D|$ — довжина чанка, $avgdl$ — середня довжина, $k_1=1{,}5$, $b=0{,}75$, $N=6686$, $n(t)$ — кількість чанків з термом (від'ємні IDF у rank_bm25 замінюються на 0,25 від середнього IDF).

**Reciprocal Rank Fusion** (Cormack et al., 2009) поєднує ранги кількох ретриверів:

$$\mathrm{RRF}(d)=\sum_{i=1}^{n}\frac{1}{k+\mathrm{rank}_i(d)},\quad k=60 \qquad (2.3)$$

Для порівняння ретриверів, крім Recall@k, використано $\mathrm{MRR@10}=\frac{1}{|Q|}\sum_{q\in Q}\frac{1}{\mathrm{rank}_q}$ (2.4).

**RAG** (Lewis et al., 2020) доповнює запит до мовної моделі знайденими фрагментами корпусу. Модель запускається локально в **Ollama** (HTTP API `localhost:11434`, Python-бібліотека `ollama`). **Контракт** на стику модель/код визначає формат виходу (текст + ідентифікатори цитат), перевірку цитат і поведінку для непридатного виходу.

## 3 Хід виконання роботи

### 3.1 Середовище та структура коду

ПК: AMD Ryzen 5 2600X (6 ядер), 16 ГБ ОЗП, NVIDIA GeForce GTX 1660 SUPER 6 ГБ, Windows. Python 3.11.9, chromadb 1.5.9, sentence-transformers 6.3.0, rank-bm25 0.2.2, ollama (Python) 0.6.5; Ollama 0.40.22 з `qwen2.5:3b` (Q4_K_M, 1,9 ГБ), генерація на GPU (`ollama ps`: 100% GPU). Індекс ЛБ-3 використано без змін.

```
src/retrieval/search.py          dense_search() з ЛБ-3 (завдання 1)
src/retrieval/bm25.py            BM25-індекс і пошук (завдання 2)
src/retrieval/hybrid.py          rrf_fuse(), Retriever, hybrid_search() (завдання 3)
src/generation/prompt.py         системний промпт, нумерація контексту (завдання 4)
src/generation/llm.py            виклик Ollama, перевірка сервера/моделі (завдання 4)
src/generation/contract.py       парсинг і валідація цитат (завдання 5)
src/pipeline/rag.py              конвеєр пошук -> промпт -> LLM -> контракт
src/cli.py                       єдиний CLI-скрипт (завдання 6)
src/evaluation/compare_retrievers.py  метрики dense/BM25/hybrid
src/evaluation/run_demo.py       демонстрація на 7 запитах
tests/test_lab4.py               10 модульних тестів
config/settings.ctx5.yaml        конфігурація експерименту з 5 чанками
reports/lab-4/                   звіт (report.md, report.pdf)
results/lab-4/                   JSON-результати запусків (метрики, приклади, відповіді)
```

Параметри (`config/settings.yaml`): `top_k`=5, `candidate_k`=20, `rrf_k`=60, `k1`=1.5, `b`=0.75, `model`=qwen2.5:3b, `temperature`=0, `seed`=42, `num_ctx`=4096, `context_chunks`=3, `max_retries`=1, `recheck_refusals`=true.

### 3.2 Щільний пошук (завдання 1)

`dense_search(query, k, cfg)` з ЛБ-3: кодування запиту тією самою моделлю, `collection.query`, подібність = 1 − distance. Клас `Retriever` тримає колекцію відкритою.

### 3.3 BM25 (завдання 2)

`rank_bm25.BM25Okapi`, індекс у пам'яті (~3 с, кешується). Токенізація: нижній регістр, `[a-z0-9]+`, без стоп-слів; до тексту чанка додається назва статті.

```
python -m src.retrieval.bm25 "Who was Alan Turing?"
1  22.404   13_chunk_0000       Alan Turing
2  19.560   13_chunk_0003       Alan Turing
3  17.876   4076_chunk_0000     Turing test
4  17.700   13_chunk_0001       Alan Turing
5  17.052   13_chunk_0002       Alan Turing
```

### 3.4 Гібридний пошук RRF (завдання 3)

`rrf_fuse(rankings, k=60)` підсумовує `1/(k + rank)` з усіх списків і зберігає ранги з кожного джерела; `hybrid_search` бере top-20 з dense і BM25 і повертає top-k.

### 3.5 Генерація через Ollama (завдання 4)

Промпт: системні правила + 3 пронумеровані чанки [1]…[3] з назвами статей + запитання. Виклик `ollama.Client(host).chat(...)` з temperature 0 і seed 42. Перед запуском перевіряється, що сервер і модель доступні.

```
1. Use only facts stated in the context passages. Do not use outside knowledge.
2. After each sentence, cite the passage(s) ... in square brackets, e.g. [1] or [2][3].
3. If at least one passage contains information that answers the question,
   give the answer, even if the passage answers it only partly.
4. Only if none of the passages contains information that answers the question,
   reply exactly: "I don't know based on the provided context."
5. Answer in English, in 1-4 short sentences.
```

### 3.6 Контракт цитування (завдання 5)

`validate(text, retrieved)`: виокремлює номери `[n]` (зокрема `[2, 3]`) і прямі `chunk_id`; перевіряє, що вони належать до чанків поточного запиту; вимагає хоча б одну цитату для відповіді; забороняє змішувати відмову з відповіддю. При порушенні — одна повторна спроба з поясненням помилки, далі статус `uncertain`. Відмова з першої спроби проходить одну повторну перевірку контексту (`recheck_refusals`).

### 3.7 CLI (завдання 6)

`python -m src.cli "<запит>" [--mode dense|bm25|hybrid] [--k 5] [--json] [--json-out файл]`

```
python -m src.cli "Who started the Linux kernel and when?" --json-out results/lab-4/answer_linux.json
==============================================================================
Запит:   Who started the Linux kernel and when?
Пошук:   hybrid   |   модель: qwen2.5:3b
Знайдені чанки (контекст промпта):
  [1] 3620_chunk_0002    Linux                    ranks: dense=1, bm25=3
  [2] 4995_chunk_0000    GNU                      ranks: dense=3, bm25=1
  [3] 3620_chunk_0000    Linux                    ranks: dense=2, bm25=2
Відповідь:
  Linus Torvalds started the Linux kernel when he was attending the University
  of Helsinki. [1]
Статус:  відповідь з цитатами
Джерела:
  [1] 3620_chunk_0002 - Linux (https://simple.wikipedia.org/wiki/Linux)
Контракт: OK; спроб: 1
Час:     пошук 1.74 с, генерація 0.45 с
Результат збережено: results\lab-4\answer_linux.json
```

## 4 Результати

### 4.1 Порівняння ретриверів (22 запити `tests/eval-set.jsonl`)

| Ретривер | Recall@1 | Recall@5 | Recall@10 | MRR@10 | мс/запит |
|---|---|---|---|---|---|
| Dense (all-MiniLM-L6-v2) | 0,773 | 0,955 | 1,000 | 0,848 | 81,2 |
| BM25 (rank_bm25) | 0,591 | 0,955 | 1,000 | 0,749 | 9,9 |
| Hybrid (RRF, k = 60) | 0,818 | 1,000 | 1,000 | 0,883 | 91,1 |

Гібрид дав Recall@5 = 1,000 (проти 0,955) і MRR@10 = 0,883. Середній перетин top-5 dense і BM25 — 2,86 з 5: ретривери помиляються на різних запитах.

Ранг першого релевантного чанка, де ретривери розходяться:

| Запит | Dense | BM25 | Hybrid |
|---|---|---|---|
| q01: What does computer science study? | 1 | 2 | 1 |
| q05: What is the Internet? | 1 | 2 | 1 |
| q07: What is computer software? | 1 | 2 | 1 |
| q09: What is malware and what kinds of harmful programs exist? | 1 | 2 | 1 |
| q10: Who started the Linux kernel and when? | 1 | 3 | 1 |
| q12: What is the difference between high-level and low-level programming languages? | 2 | 1 | 1 |
| q13: Name some examples of programming languages. | 2 | 3 | 3 |
| q19: When was Internet Explorer 1 first released? | 8 | 3 | 4 |
| q20: What is BSD and which systems are based on it? | 1 | 3 | 2 |
| q21: What is a molecule made of? | 3 | 7 | 3 |
| q22: What does Newton's second law of motion say about force and mass? | 5 | 1 | 1 |

Чутливість до k:

| k | Recall@1 | Recall@5 | MRR@10 |
|---|---|---|---|
| 1 | 0,818 | 0,955 | 0,879 |
| 10 | 0,818 | 1,000 | 0,880 |
| 30 | 0,818 | 1,000 | 0,883 |
| 60 | 0,818 | 1,000 | 0,883 |
| 100 | 0,818 | 1,000 | 0,883 |

Результат стабільний для k = 10…100; k = 60 залишено.

### 4.2 Приклади видачі (top-3; повністю — `results/lab-4/retriever_examples.txt`)

| Запит | Dense | BM25 | Hybrid |
|---|---|---|---|
| Who was Alan Turing? | 13_chunk_0001 Alan Turing<br>13_chunk_0003 Alan Turing<br>4076_chunk_0000 Turing test | 13_chunk_0000 Alan Turing<br>13_chunk_0003 Alan Turing<br>4076_chunk_0000 Turing test | 13_chunk_0003 Alan Turing<br>13_chunk_0001 Alan Turing<br>13_chunk_0000 Alan Turing |
| Which simple card sorting algorithm swaps pairs of cards until everything is in order? | 110_chunk_0001 Computer science<br>6131_chunk_0005 Contract bridge<br>6131_chunk_0003 Contract bridge | 110_chunk_0001 Computer science<br>6131_chunk_0000 Contract bridge<br>6131_chunk_0001 Contract bridge | 110_chunk_0001 Computer science<br>6131_chunk_0000 Contract bridge<br>6131_chunk_0005 Contract bridge |
| When was Internet Explorer 1 first released? | 3427_chunk_0000 Internet Explorer<br>3427_chunk_0006 Internet Explorer<br>3427_chunk_0008 Internet Explorer | 3427_chunk_0008 Internet Explorer<br>3427_chunk_0012 Internet Explorer<br>3427_chunk_0002 Internet Explorer | 3427_chunk_0008 Internet Explorer<br>3427_chunk_0006 Internet Explorer<br>3427_chunk_0003 Internet Explorer |
| What is BSD and which systems are based on it? | 6502_chunk_0000 Berkeley Software Distribution<br>4822_chunk_0002 UNIX<br>3752_chunk_0001 List of operating systems | 4822_chunk_0002 UNIX<br>3752_chunk_0000 List of operating systems<br>6502_chunk_0000 Berkeley Software Distribution | 4822_chunk_0002 UNIX<br>6502_chunk_0000 Berkeley Software Distribution<br>3752_chunk_0000 List of operating systems |
| Why do some governments block the internet? | 362_chunk_0001 Internet<br>362_chunk_0000 Internet<br>905_chunk_0000 World Wide Web | 362_chunk_0001 Internet<br>5159_chunk_0007 Lady Jane Grey<br>32_chunk_0000 Abbreviation | 362_chunk_0001 Internet<br>362_chunk_0000 Internet<br>312_chunk_0000 Government |

BM25 виграє на точних назвах і числах (Internet Explorer 1, Newton's second law), dense — на описових запитах. Запит про сортування карт тягне статтю Contract bridge в обидва ретривери.

### 4.3 Відповіді системи на 7 запитів (hybrid, 3 чанки, промпт v2; `results/lab-4/demo_answers.txt`)

| № | Запит | Статус | Цитати | Спроб |
|---|---|---|---|---|
| 1 | Who was Alan Turing and how did he help win World War II? | відповідь | [1] 13_chunk_0001 | 1 |
| 2 | Who started the Linux kernel and when? | відповідь | [1] 3620_chunk_0002 | 1 |
| 3 | What are the four main actions a computer performs? | відповідь | [1] 112_chunk_0000 | 1 |
| 4 | What is the difference between high-level and low-level programming languages? | відповідь | [1] 6362_chunk_0001 | 1 |
| 5 | Which simple card sorting algorithm swaps pairs of cards until everything is in order? | відмова (хибна) | — | 2 |
| 6 | What is a hash table and why is it used in computer science? (поза корпусом) | відмова (коректна) | — | 2 |
| 7 | Who won the 2022 FIFA World Cup? (поза корпусом) | відмова (коректна) | — | 2 |

```
Запит:   Who was Alan Turing and how did he help win World War II?
Знайдені чанки: [1] 13_chunk_0001 Alan Turing  (dense=1, bm25=1)
                [2] 13_chunk_0002 Alan Turing  (dense=2, bm25=3)
                [3] 4076_chunk_0000 Turing test (dense=7, bm25=5)
Відповідь:
  Alan Turing was a founder of modern-day computer science and artificial
  intelligence who designed a machine at Bletchley Park to break secret Enigma
  encrypted messages used by the Nazi German war machine. This made the single
  biggest contribution to the Allied victory in the war against Nazi Germany,
  saving the lives of an estimated 2 million people and shortening World War
  II. [1]
Статус:  відповідь з цитатами; Контракт: OK; спроб: 1
```

```
Запит:   What is a hash table and why is it used in computer science?
Знайдені чанки: [1] 6501_chunk_0000 Collision detection (dense=6, bm25=8)
                [2] 110_chunk_0000 Computer science     (dense=13, bm25=3)
                [3] 112_chunk_0011 Computer             (dense=1)
Відповідь:
  I don't know based on the provided context.
Статус:  відмова (недостатньо контексту); Контракт: OK; спроб: 2
```

Усі 7 відповідей пройшли контракт; середній час генерації — 3,19 с на запит (разом із повторними перевірками відмов). На окремому запиті про BSD (`python -m src.cli "What is BSD and which systems are based on it?" --json`) перша відповідь не мала цитат, контракт повернув помилку «the answer has no citations», друга спроба дала відповідь з [2].

### 4.4 Налаштування промпта і кількості чанків

| Конфігурація | Відповіді на 5 запитів з корпусу | Коректні відмови (з 2) | Повторних спроб | Сер. генерація, с |
|---|---|---|---|---|
| Промпт v1, 5 чанків | 2 з 5 | 2 | 0 | 5,20 |
| Промпт v2 + перевірка відмов, 5 чанків | 3 з 5 | 2 | 4 | 6,44 |
| Промпт v2 + перевірка відмов, 3 чанки (фінальна) | 4 з 5 | 2 | 3 | 0,99 |

Промпт v1 давав надмірні відмови навіть із правильним чанком на позиції [1]. Переформулювання правил і повторна перевірка відмови додали одну відповідь; зменшення контексту з 5 до 3 чанків прибрало відволікаючі фрагменти і дало відповідь про Linux. Частину різниці в часі дає «прогріта» модель у відеопам'яті.

### 4.5 Сильні та слабкі сторони

**Сильні:**

- Гібридний пошук поєднує переваги обох ретриверів: Recall@5 = 1,000 і MRR@10 = 0,883 на наборі ЛБ-3; релевантний чанк для всіх 5 демонстраційних запитів з корпусу стояв у контексті на позиції [1].
- Система не вигадує відповідей поза корпусом: обидва такі запити (зокрема hash table зі сценарію ЛБ-1) отримали коректну відмову, без цитат на нерелевантні чанки.
- Контракт працює: усі цитати посилаються лише на чанки поточного запиту; у запиті про BSD перша відповідь не мала жодної цитати, контракт це виявив, і повторна спроба дала відповідь з [2].
- Повністю локальна й безкоштовна: генерація займає 0,5–8 с на GTX 1660 SUPER, пошук після завантаження моделей — десятки мілісекунд; всі параметри в YAML, структурований JSON-вихід зручний для ЛБ-5.

**Слабкі:**

- Хибні відмови моделі 3B. На запит про сортування карт потрібний чанк стоїть першим, але модель відмовляє навіть після повторної перевірки; у першій версії промпта відмов було 5 із 7. Модель чутлива до відволікаючих фрагментів (Contract bridge у тому ж контексті).
- Неповні відповіді: на запит «Who started the Linux kernel and when?» модель не назвала рік 1991, хоча він є в чанку [1]; складені запитання з двох частин закриваються частково.
- Контракт перевіряє формальну належність цитат, а не підтвердженість змісту: у відповіді про BSD два речення без цитат, а в кінці скопійовано службовий фрагмент вікі-сторінки «Other websites FreeBSD homepage …». Перевірки, що кожне речення спирається на процитований чанк, немає.
- Недетермінованість: навіть з temperature = 0 і фіксованим seed формулювання відповідей на GPU відрізняється між запусками, а час генерації залежить від того, чи модель уже завантажена у відеопам'ять.
- Обмеження даних з попередніх лаб: корпус не тематичний (немає статті про hash table), а 76,5 % чанків довші за 256 токенів і обрізаються моделлю ембедингів.

## Висновки

1) Щільний пошук реалізовано функцією dense_search над індексом Chroma з ЛБ-3 (all-MiniLM-L6-v2, HNSW); на наборі з 22 запитів Recall@5 = 0,955, MRR@10 = 0,848.

2) Розріджений пошук BM25 реалізовано на rank_bm25 (k1 = 1,5, b = 0,75, назва статті додається до тексту): Recall@5 = 0,955, MRR@10 = 0,749, 9,9 мс на запит. Порівняння на 5 прикладах показало, що BM25 виграє на запитах з точними назвами й числами (Internet Explorer 1, Newton's second law), а dense — на описових запитах.

3) Гібридний пошук через RRF (k = 60, по 20 кандидатів) дав найкращі показники: Recall@5 = 1,000, Recall@1 = 0,818, MRR@10 = 0,883; результат стабільний для k від 10 до 100.

4) Етап генерації використовує локальну модель qwen2.5:3b в Ollama 0.40.22 (GPU): промпт з 3 пронумерованими чанками, інструкції цитувати [n] і відмовлятися за недостатнього контексту. Підбір промпта та кількості чанків збільшив кількість відповідей на запити з корпусу з 2 до 4 із 5 без жодної хибної відповіді поза корпусом.

5) Контракт на стику модель/код виокремлює цитати, перевіряє їх належність до знайдених чанків, виконує одну повторну спробу і в разі повторного порушення повертає статус uncertain; усі 7 фінальних відповідей пройшли перевірку, а пропущені цитати у відповіді про BSD виправлено повторною спробою.

6) Компоненти з'єднано в CLI src/cli.py з виводом у консоль або JSON; на 7 запитах система дала 4 відповіді з цитатами, 2 коректні відмови та 1 хибну відмову. Основні напрями покращення для ЛБ-5: перевірка підтвердженості кожного речення, більша модель (qwen2.5:7b вміщується в 6 ГБ відеопам'яті) і тестування стійкості на розширеному золотому наборі.

## Посилання

- Репозиторій: <https://github.com/NureKushnirukDenys/rag-project-kushniruk>
- Тег: <https://github.com/NureKushnirukDenys/rag-project-kushniruk/releases/tag/lab-4>
- Відеозапис захисту: <https://youtu.be/7ai5q2lKGyk>

## Декларація щодо використання інструментів штучного інтелекту

- Сервіси та моделі: Claude Opus 5.5 (Anthropic), середовище Claude Code.
- Роль: консультаційна підтримка щодо вимог лабораторної роботи № 4, проєктування та написання коду BM25, RRF, промпта, контракту цитування та CLI мовою Python, встановлення Ollama, підготовка чернетки звіту.
- Обсяг: код ЛБ-4 — переважно правки за допомогою ШІ з подальшим переглядом і запуском.
- Перевірка: код запущено на власному ПК (Ollama на GPU); 10 модульних тестів пройдено; метрики ретриверів звірено з результатами ЛБ-3 (dense Recall@5 = 0,955 збігся); кожну відповідь моделі перевірено вручну за текстом процитованих чанків.
- Спостереження: перша версія промпта, яку запропонував ШІ, давала надмірну кількість відмов на реальному запуску; виправлення потребувало кількох ітерацій і порівняння результатів, а не лише генерації коду.

## Перелік джерел посилання

1. Методичні вказівки до виконання лабораторних робіт з дисципліни «Технології розробки гібридних систем штучного інтелекту» / упоряд. Д. С. Дашенков. Харків : ХНУРЕ, 2026. 32 с.
2. Robertson S., Zaragoza H. The Probabilistic Relevance Framework: BM25 and Beyond // Foundations and Trends in Information Retrieval. 2009. Vol. 3, No. 4. P. 333–389.
3. Brown D. rank_bm25: A collection of BM25 algorithms in Python. URL: https://github.com/dorianbrown/rank_bm25 (дата звернення: 16.12.2026).
4. Cormack G. V., Clarke C. L. A., Buettcher S. Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods // Proc. SIGIR. 2009. P. 758–759.
5. Lewis P., Perez E., Piktus A. et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks // Advances in NeurIPS. 2020. Vol. 33. P. 9459–9474.
6. Ollama — documentation and model library. URL: https://ollama.com/ (дата звернення: 16.12.2026).
7. Ollama Python library. URL: https://github.com/ollama/ollama-python (дата звернення: 16.12.2026).
8. Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115. 2024.
9. Vespa.ai. Hybrid Text Search Tutorial. URL: https://docs.vespa.ai/en/tutorials/hybrid-search.html (дата звернення: 16.12.2026).
10. Reimers N., Gurevych I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks // Proc. EMNLP-IJCNLP. 2019. P. 3982–3992.
11. Chroma documentation. URL: https://docs.trychroma.com/ (дата звернення: 16.12.2026).
