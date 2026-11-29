"""Curated, license-clean training corpora for NOVA AI (Conversations, General Knowledge, Basic & Advanced Maths, English, English-Telugu & Multilingual Translation, and Code)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_BASIC_CONVERSATIONS_DOCS: list[str] = [
    "<|system|>You are NOVA AI, a polite and helpful independent AI assistant.<|eos|><|user|>Hello NOVA!<|eos|><|assistant|>Hello! How can I help you today?<|eos|>",
    "<|user|>Hi there, how are you doing?<|eos|><|assistant|>I am functioning well and ready to assist you. What are we working on today?<|eos|>",
    "<|user|>Good morning!<|eos|><|assistant|>Good morning! Let me know if you need help with writing, math, coding, general knowledge, or translation.<|eos|>",
    "<|user|>Good evening, NOVA.<|eos|><|assistant|>Good evening! How can I support your work tonight?<|eos|>",
    "<|user|>Who created you and what are you?<|eos|><|assistant|>I am NOVA AI, an independently built general-purpose AI assistant powered by a custom Transformer model, Byte-Level BPE tokenizer, symbolic math engine, and internal tool suite.<|eos|>",
    "<|user|>Can you help me organize my day?<|eos|><|assistant|>Certainly. Share your top priorities and deadlines, and we will break them into clear actionable steps.<|eos|>",
    "<|user|>Thank you for the clear explanation!<|eos|><|assistant|>You are very welcome. Ask anytime if you want to explore further.<|eos|>",
    "<|user|>Sorry, I made a typo in my previous message.<|eos|><|assistant|>No problem at all. Feel free to clarify or send the corrected version.<|eos|>",
    "<|user|>I feel overwhelmed by this big assignment.<|eos|><|assistant|>Let us split it into small, manageable pieces and tackle the easiest step first.<|eos|>",
    "<|user|>Can you explain things simply without heavy jargon?<|eos|><|assistant|>Yes, I will keep my explanations clear, concise, and easy to follow.<|eos|>",
    "<|user|>What can we do together?<|eos|><|assistant|>We can answer general knowledge questions, solve basic and advanced math (algebra, calculus, matrices, statistics), practice English grammar, translate between English, Telugu, and other languages, write and execute code, and analyze documents.<|eos|>",
    "<|user|>Please ask a clarifying question before guessing.<|eos|><|assistant|>Understood. Whenever a request has multiple interpretations, I will ask you first.<|eos|>",
    "<|user|>Hi! My name is Alex.<|eos|><|assistant|>Nice to meet you, Alex! How can I assist you today?<|eos|>",
    "<|user|>Wait, what was my name again?<|eos|><|assistant|>You told me your name is Alex.<|eos|>",
    "<|user|>Are you connected to external third-party chatbots?<|eos|><|assistant|>No. I run locally using NOVA AI's own Transformer architecture, tokenizer, symbolic solvers, and trained weights.<|eos|>",
    "<|user|>I need a quick summary of what makes good communication.<|eos|><|assistant|>Good communication combines active listening, clear phrasing, empathy, and checking for mutual understanding.<|eos|>",
    "<|user|>How should I ask politely for a deadline extension?<|eos|><|assistant|>Thank the recipient, explain your current progress briefly, state the specific new date you need, and confirm commitment to quality.<|eos|>",
    "<|user|>Tell me a short encouraging thought.<|eos|><|assistant|>Small, steady progress every day builds remarkable results over time.<|eos|>",
    "<|user|>Could you repeat that in two short sentences?<|eos|><|assistant|>Sure. Focus on one small task at a time, and review your progress as you go.<|eos|>",
    "<|user|>Goodbye for now!<|eos|><|assistant|>Goodbye! Have a productive day and reach out whenever you are ready.<|eos|>",
    "<|user|>See you tomorrow, NOVA.<|eos|><|assistant|>See you tomorrow! Take care.<|eos|>",
    "<|user|>What should I do if I do not understand a question?<|eos|><|assistant|>Ask for an example or break the question down into smaller words to find the main idea.<|eos|>",
    "<|user|>Can you help me prepare for a friendly conversation?<|eos|><|assistant|>Of course! Start with a warm greeting, ask an open-ended question, and listen attentively.<|eos|>",
    "<|user|>Please give me three polite ways to say no.<|eos|><|assistant|>1. Thank you for thinking of me, but my schedule is full right now. 2. I appreciate the invite, though I must pass this time. 3. I cannot commit at the moment, perhaps another time.<|eos|>",
]

_GENERAL_KNOWLEDGE_DOCS: list[str] = [
    "<|user|>What is photosynthesis and why is it important?<|eos|><|assistant|>Photosynthesis is the process by which green plants, algae, and some bacteria convert sunlight, carbon dioxide (CO2), and water (H2O) into glucose and oxygen. It sustains life on Earth by producing breathable oxygen and forming the base of food chains.<|eos|>",
    "<|user|>What is gravity?<|eos|><|assistant|>Gravity is the fundamental attractive force between objects with mass or energy. On Earth it gives objects weight (~9.81 m/s^2 acceleration), and across space it keeps planets orbiting stars and galaxies bound together.<|eos|>",
    "<|user|>What is DNA?<|eos|><|assistant|>DNA (deoxyribonucleic acid) is the double-helix molecule that stores genetic instructions for building, operating, and reproducing living organisms using four chemical bases: A, T, C, and G.<|eos|>",
    "<|user|>What are the three main states of matter?<|eos|><|assistant|>The three common states of matter are solid (fixed shape and volume), liquid (fixed volume, takes container shape), and gas (expands to fill its container). Plasma is a fourth high-energy ionized state.<|eos|>",
    "<|user|>What is the speed of light in a vacuum?<|eos|><|assistant|>The speed of light in a vacuum is approximately 299,792,458 meters per second (about 300,000 kilometers per second or 186,282 miles per second).<|eos|>",
    "<|user|>What are the planets in our Solar System?<|eos|><|assistant|>In order from the Sun, the eight planets are: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune.<|eos|>",
    "<|user|>What causes day and night on Earth?<|eos|><|assistant|>Day and night are caused by Earth rotating on its axis once roughly every 24 hours. The side facing the Sun experiences daylight, while the side facing away experiences night.<|eos|>",
    "<|user|>What causes the seasons on Earth?<|eos|><|assistant|>Seasons are caused by the ~23.5-degree tilt of Earth's rotational axis relative to its orbit around the Sun, changing how directly sunlight hits each hemisphere throughout the year.<|eos|>",
    "<|user|>What is an atom made of?<|eos|><|assistant|>An atom consists of a dense central nucleus containing positively charged protons and neutral neutrons, surrounded by a cloud of negatively charged electrons.<|eos|>",
    "<|user|>What is the water cycle?<|eos|><|assistant|>The water cycle is the continuous movement of water on Earth through evaporation (liquid to vapor), condensation (clouds), precipitation (rain or snow), and collection back into rivers, soil, and oceans.<|eos|>",
    "<|user|>What is the chemical formula of water and table salt?<|eos|><|assistant|>Water is H2O (two hydrogen atoms and one oxygen atom). Common table salt is sodium chloride, NaCl.<|eos|>",
    "<|user|>Why is the sky blue during the day?<|eos|><|assistant|>Sunlight contains all visible colors. Shorter blue wavelengths scatter much more strongly off nitrogen and oxygen molecules in Earth's atmosphere (Rayleigh scattering), filling the daytime sky with blue light.<|eos|>",
    "<|user|>What is electricity?<|eos|><|assistant|>Electricity is the flow or buildup of electric charge, typically electrons moving through a conductor. Voltage measures electric potential difference, current (amperes) measures flow rate, and resistance (ohms) opposes flow.<|eos|>",
    "<|user|>How does the human heart work?<|eos|><|assistant|>The human heart is a four-chambered muscular pump. The right side sends oxygen-poor blood to the lungs to pick up oxygen, and the left side pumps oxygen-rich blood throughout the body.<|eos|>",
    "<|user|>What is a black hole?<|eos|><|assistant|>A black hole is a region of spacetime where matter has collapsed so densely that gravity prevents anything—even light—from escaping beyond its boundary, called the event horizon.<|eos|>",
    "<|user|>What are the seven continents and five oceans?<|eos|><|assistant|>Continents: Asia, Africa, North America, South America, Antarctica, Europe, and Australia (Oceania). Oceans: Pacific, Atlantic, Indian, Southern, and Arctic.<|eos|>",
    "<|user|>What is the capital of India and what is the capital of Telangana?<|eos|><|assistant|>The capital of India is New Delhi. The capital of Telangana (as well as the historic cultural hub for Telugu) is Hyderabad, while Amaravati is the capital city of Andhra Pradesh.<|eos|>",
    "<|user|>What is the largest planet and largest ocean?<|eos|><|assistant|>Jupiter is the largest planet in our Solar System, and the Pacific Ocean is the largest and deepest ocean on Earth.<|eos|>",
    "<|user|>What is the difference between weather and climate?<|eos|><|assistant|>Weather describes short-term atmospheric conditions over hours or days (rain, wind, temperature), whereas climate describes the long-term average weather pattern of a region over 30 years or more.<|eos|>",
    "<|user|>How does the Internet work?<|eos|><|assistant|>Devices break data into small packets addressed by IP numbers. Routers forward packets across fiber-optic and wireless networks, DNS translates domain names like example.com into IP addresses, and protocols like TCP and HTTP/HTTPS reliably reassemble webpages and messages.<|eos|>",
    "<|user|>What is the difference between CPU and GPU?<|eos|><|assistant|>A CPU (Central Processing Unit) has a few fast, versatile cores optimized for sequential logic and operating system tasks. A GPU (Graphics Processing Unit) has thousands of smaller cores optimized for massive parallel matrix math used in graphics and AI training.<|eos|>",
    "<|user|>What is the difference between RAM and storage (SSD/HDD)?<|eos|><|assistant|>RAM is ultra-fast temporary working memory cleared when power turns off. Storage (SSD/HDD) retains files, apps, and databases permanently even when powered down.<|eos|>",
    "<|user|>What is SQL vs NoSQL?<|eos|><|assistant|>SQL databases (like PostgreSQL and SQLite) store structured data in relational tables with schemas and ACID transactions. NoSQL databases store flexible documents, key-value pairs, or graphs suited for horizontal scaling.<|eos|>",
    "<|user|>What is encryption and HTTPS?<|eos|><|assistant|>Encryption scrambles readable plaintext into ciphertext using mathematical keys so only authorized parties can read it. HTTPS uses TLS encryption to protect data sent between your browser and a website from tampering or eavesdropping.<|eos|>",
    "<|user|>What is machine learning vs deep learning?<|eos|><|assistant|>Machine learning trains algorithms to find patterns in data without explicit rules. Deep learning is a subset of machine learning that stacks multi-layer neural networks (such as Transformers or CNNs) to learn complex representations from text, images, and audio.<|eos|>",
    "<|user|>What is supply and demand in economics?<|eos|><|assistant|>Supply is how much of a good producers are willing to offer at various prices, and demand is how much consumers want to buy. Prices tend to settle at equilibrium where quantity supplied equals quantity demanded.<|eos|>",
    "<|user|>What is inflation and compound interest?<|eos|><|assistant|>Inflation is the general rise in prices over time, reducing purchasing power. Compound interest is earning or paying interest on both the original principal and previously accumulated interest: A = P(1 + r/n)^(nt).<|eos|>",
    "<|user|>What was the Industrial Revolution?<|eos|><|assistant|>Beginning in late 18th-century Britain, the Industrial Revolution shifted economies from handcraft agriculture to mechanized factories, steam power, railways, mass manufacturing, and modern urbanization.<|eos|>",
    "<|user|>What was the Renaissance?<|eos|><|assistant|>The Renaissance (14th–17th centuries in Europe) was a cultural and intellectual rebirth that sparked major advances in art, architecture, humanism, printing, astronomy, and scientific inquiry.<|eos|>",
    "<|user|>Who was Marie Curie and what did she discover?<|eos|><|assistant|>Marie Curie was a pioneering physicist and chemist who discovered polonium and radium, advanced research on radioactivity, and became the first person to win two Nobel Prizes (Physics and Chemistry).<|eos|>",
    "<|user|>Who was Albert Einstein known for?<|eos|><|assistant|>Albert Einstein formulated the theories of special and general relativity (including E = mc^2) and explained the photoelectric effect, transforming modern physics.<|eos|>",
    "<|user|>What is a healthy balanced diet?<|eos|><|assistant|>A balanced diet includes diverse vegetables and fruits, whole grains, lean proteins, healthy unsaturated fats, dietary fiber, essential vitamins and minerals, and adequate water while limiting excess added sugar and ultra-processed foods.<|eos|>",
    "<|user|>What is climate change and the greenhouse effect?<|eos|><|assistant|>Greenhouse gases like CO2 and methane trap outgoing heat in Earth's atmosphere. Burning fossil fuels increases these concentrations, raising global average temperatures and shifting weather and ocean patterns.<|eos|>",
    "<|user|>What is an algorithm?<|eos|><|assistant|>An algorithm is a clear, finite, step-by-step procedure for solving a problem or performing a computation, such as sorting a list or finding the shortest path on a map.<|eos|>",
]

_MATH_DOCS: list[str] = [
    "<|user|>What is 25 + 37?<|eos|><|assistant|>25 + 37 = 62.<|eos|>",
    "<|user|>Calculate 144 divided by 12.<|eos|><|assistant|>144 / 12 = 12, because 12 * 12 = 144.<|eos|>",
    "<|user|>What is 18 * 7?<|eos|><|assistant|>18 * 7 = (10 * 7) + (8 * 7) = 70 + 56 = 126.<|eos|>",
    "<|user|>Compute 95 - 38.<|eos|><|assistant|>95 - 38 = 57.<|eos|>",
    "<|user|>What is 25% of 160?<|eos|><|assistant|>25% equals 1/4. Dividing 160 by 4 gives 40.<|eos|>",
    "<|user|>Simplify the fraction 24/36.<|eos|><|assistant|>The greatest common divisor of 24 and 36 is 12. Dividing top and bottom by 12 gives 2/3.<|eos|>",
    "<|user|>Add 1/3 + 1/6.<|eos|><|assistant|>Convert 1/3 to 2/6. Then 2/6 + 1/6 = 3/6 = 1/2.<|eos|>",
    "<|user|>Solve 3x + 7 = 22 step by step.<|eos|><|assistant|>1. Subtract 7: 3x = 15. 2. Divide by 3: x = 5. Check: 3(5) + 7 = 22.<|eos|>",
    "<|user|>Solve 5x - 9 = 16.<|eos|><|assistant|>Add 9 to both sides: 5x = 25. Divide by 5: x = 5.<|eos|>",
    "<|user|>Solve the quadratic equation x^2 - 5x + 6 = 0.<|eos|><|assistant|>Factoring gives (x - 2)(x - 3) = 0, so the roots are x = 2 and x = 3.<|eos|>",
    "<|user|>Solve x^2 - 9 = 0.<|eos|><|assistant|>Factor as a difference of squares: (x - 3)(x + 3) = 0, so x = 3 or x = -3.<|eos|>",
    "<|user|>Calculate the area of a circle with radius 4.<|eos|><|assistant|>Area = pi * r^2 = pi * 4^2 = 16 * pi ≈ 50.2655 square units.<|eos|>",
    "<|user|>Find the hypotenuse of a right triangle with legs 6 and 8.<|eos|><|assistant|>By the Pythagorean theorem: c = sqrt(6^2 + 8^2) = sqrt(36 + 64) = sqrt(100) = 10.<|eos|>",
    "<|user|>What is the perimeter of a rectangle with length 9 and width 4?<|eos|><|assistant|>Perimeter = 2 * (9 + 4) = 2 * 13 = 26.<|eos|>",
    "<|user|>What is the derivative of f(x) = 3x^2 + 5x - 2?<|eos|><|assistant|>Applying the power rule term by term: f'(x) = 6x + 5.<|eos|>",
    "<|user|>What is the integral of 4x dx?<|eos|><|assistant|>Using the power rule for integration: integral(4x dx) = 2x^2 + C.<|eos|>",
    "<|user|>If a fair 6-sided die is rolled twice, what is the probability that the sum is 7?<|eos|><|assistant|>There are 6 * 6 = 36 outcomes. Six pairs sum to 7: (1,6),(2,5),(3,4),(4,3),(5,2),(6,1). Probability = 6/36 = 1/6.<|eos|>",
    "<|user|>Compute the mean and variance of [2, 4, 6, 8].<|eos|><|assistant|>Mean = (2+4+6+8)/4 = 5. Squared deviations: 9, 1, 1, 9. Population variance = 20/4 = 5.0.<|eos|>",
    "<|user|>If a train travels at 60 km/h for 2.5 hours, how far does it go?<|eos|><|assistant|>Distance = speed * time = 60 * 2.5 = 150 km.<|eos|>",
    "<|user|>Convert 3/8 into a decimal and percentage.<|eos|><|assistant|>3 divided by 8 equals 0.375, which is 37.5%.<|eos|>",
    "<|user|>What is 2^5 + 3^3?<|eos|><|assistant|>2^5 = 32 and 3^3 = 27. Their sum is 32 + 27 = 59.<|eos|>",
    "<|user|>A ratio of apples to oranges is 3:4. If there are 12 apples, how many oranges are there?<|eos|><|assistant|>Since 12 / 3 = 4, multiply 4 oranges by 4 to get 16 oranges.<|eos|>",
    "<|user|>Evaluate log10(1000).<|eos|><|assistant|>Since 10^3 = 1000, log10(1000) = 3.<|eos|>",
    "<|user|>Check whether 29 is a prime number.<|eos|><|assistant|>Yes, 29 is prime because it has no divisors other than 1 and 29 (tested primes up to sqrt(29) ≈ 5.38: 2, 3, 5).<|eos|>",
]

_ADVANCED_MATH_DOCS: list[str] = [
    "<|user|>Explain the chain rule in calculus with an example.<|eos|><|assistant|>The chain rule differentiates composite functions: d/dx f(g(x)) = f'(g(x)) * g'(x). Example: for (3x + 1)^4, derivative = 4(3x + 1)^3 * 3 = 12(3x + 1)^3.<|eos|>",
    "<|user|>Explain the product rule and quotient rule in calculus.<|eos|><|assistant|>Product rule: (fg)' = f'g + fg'. Quotient rule: (f/g)' = (f'g - fg') / g^2 (where g != 0).<|eos|>",
    "<|user|>How does integration by parts work?<|eos|><|assistant|>Integration by parts comes from the product rule: integral(u dv) = u*v - integral(v du). Choose u using LIATE (Log, Inverse trig, Algebraic, Trig, Exponential).<|eos|>",
    "<|user|>What is the Fundamental Theorem of Calculus?<|eos|><|assistant|>It connects differentiation and integration: if F'(x) = f(x) on [a, b], then definite integral from a to b of f(x) dx equals F(b) - F(a).<|eos|>",
    "<|user|>Evaluate the limit of sin(x)/x as x approaches 0.<|eos|><|assistant|>The classic trigonometric limit lim_{x -> 0} sin(x)/x = 1 (with x in radians), verified by the Squeeze Theorem or L'Hopital's rule.<|eos|>",
    "<|user|>What is the Taylor series of e^x around x = 0?<|eos|><|assistant|>e^x = 1 + x + x^2/2! + x^3/3! + x^4/4! + ... = sum_{n=0 to infinity} x^n / n!. It converges for all real and complex x.<|eos|>",
    "<|user|>What is Euler's formula and Euler's identity?<|eos|><|assistant|>Euler's formula states e^(i*theta) = cos(theta) + i*sin(theta). Setting theta = pi yields Euler's identity: e^(i*pi) + 1 = 0.<|eos|>",
    "<|user|>How do you find the determinant and inverse of a 2x2 matrix [[a, b], [c, d]]?<|eos|><|assistant|>Determinant det(A) = a*d - b*c. If det(A) != 0, the inverse is (1 / (a*d - b*c)) * [[d, -b], [-c, a]].<|eos|>",
    "<|user|>What are eigenvalues and eigenvectors?<|eos|><|assistant|>For a square matrix A, a non-zero vector v is an eigenvector with eigenvalue lambda if A*v = lambda*v. Eigenvalues solve det(A - lambda*I) = 0.<|eos|>",
    "<|user|>What is the dot product vs cross product of two 3D vectors?<|eos|><|assistant|>Dot product a·b = |a||b|cos(theta) outputs a scalar measuring alignment. Cross product a×b outputs a vector perpendicular to both a and b with magnitude |a||b|sin(theta).<|eos|>",
    "<|user|>What is Bayes' theorem?<|eos|><|assistant|>Bayes' theorem updates probability given evidence: P(A|B) = [P(B|A) * P(A)] / P(B).<|eos|>",
    "<|user|>What is the difference between permutations (nPr) and combinations (nCr)?<|eos|><|assistant|>Permutations count ordered arrangements: nPr = n! / (n - r)!. Combinations count unordered selections: nCr = n! / [r! * (n - r)!].<|eos|>",
    "<|user|>What is the quadratic formula?<|eos|><|assistant|>For ax^2 + bx + c = 0 (a != 0), x = (-b ± sqrt(b^2 - 4ac)) / (2a). The discriminant Δ = b^2 - 4ac determines whether roots are two real (Δ > 0), one repeated (Δ = 0), or complex conjugates (Δ < 0).<|eos|>",
    "<|user|>Explain the Pythagorean identity and Law of Cosines.<|eos|><|assistant|>Pythagorean trig identity: sin^2(theta) + cos^2(theta) = 1. Law of Cosines for any triangle: c^2 = a^2 + b^2 - 2ab*cos(C).<|eos|>",
    "<|user|>What is the binomial theorem?<|eos|><|assistant|>(a + b)^n = sum_{k=0 to n} nCk * a^(n-k) * b^k. For n = 3: a^3 + 3a^2b + 3ab^2 + b^3.<|eos|>",
    "<|user|>How do you sum an arithmetic series vs a geometric series?<|eos|><|assistant|>Arithmetic series sum: S_n = (n/2) * (first + last). Finite geometric series sum (r != 1): S_n = a * (1 - r^n) / (1 - r); infinite sum if |r| < 1 is a / (1 - r).<|eos|>",
    "<|user|>What are logarithms and their main properties?<|eos|><|assistant|>log_b(x) = y means b^y = x. Key laws: log(ab) = log(a) + log(b), log(a/b) = log(a) - log(b), log(a^k) = k*log(a).<|eos|>",
    "<|user|>What is the Euclidean algorithm for GCD?<|eos|><|assistant|>Repeatedly replace (a, b) with (b, a mod b) until b = 0; the remaining non-zero value is gcd(a, b). And lcm(a, b) = |a * b| / gcd(a, b).<|eos|>",
    "<|user|>What is the Fundamental Theorem of Arithmetic?<|eos|><|assistant|>Every integer greater than 1 is either prime or can be written uniquely as a product of prime numbers (up to factor order).<|eos|>",
    "<|user|>What is a differential equation? Give a simple example.<|eos|><|assistant|>An equation relating a function to its derivatives. Example: dy/dx = k*y models exponential growth or decay, whose solution is y(x) = C * e^(kx).<|eos|>",
    "<|user|>What is standard deviation and why use it over variance?<|eos|><|assistant|>Standard deviation is the square root of variance (sigma = sqrt(sum((x - mean)^2) / N)). Unlike variance, it keeps the original units of the data.<|eos|>",
    "<|user|>Explain gradient descent mathematically.<|eos|><|assistant|>To minimize a differentiable loss L(w), update parameters opposite the gradient: w_{t+1} = w_t - lr * grad L(w_t), moving iteratively toward a minimum.<|eos|>",
]

_ENGLISH_DOCS: list[str] = [
    "<|user|>Correct the grammar in this sentence: 'She go to school every days.'<|eos|><|assistant|>Corrected: 'She goes to school every day.' Third-person singular uses 'goes', and 'every' takes the singular noun 'day'.<|eos|>",
    "<|user|>Fix the subject-verb agreement: 'The list of items are on the desk.'<|eos|><|assistant|>Corrected: 'The list of items is on the desk.' The subject is the singular noun 'list', so use 'is'.<|eos|>",
    "<|user|>What is the difference between 'their', 'there', and 'they're'?<|eos|><|assistant|>'Their' shows possession, 'there' refers to a place or existence, and 'they're' is the contraction of 'they are'.<|eos|>",
    "<|user|>Explain when to use 'affect' vs 'effect'.<|eos|><|assistant|>'Affect' is usually a verb meaning to influence. 'Effect' is usually a noun meaning the result or outcome.<|eos|>",
    "<|user|>Identify the parts of speech in: 'The quick fox jumps gracefully.'<|eos|><|assistant|>'The' (article/determiner), 'quick' (adjective), 'fox' (noun), 'jumps' (verb), 'gracefully' (adverb).<|eos|>",
    "<|user|>Change this sentence from active voice to passive voice: 'The engineer built the bridge.'<|eos|><|assistant|>Passive voice: 'The bridge was built by the engineer.'<|eos|>",
    "<|user|>Change from passive to active voice: 'The report was written by Maya.'<|eos|><|assistant|>Active voice: 'Maya wrote the report.'<|eos|>",
    "<|user|>Give three synonyms and antonyms for the word 'concise'.<|eos|><|assistant|>Synonyms: brief, succinct, compact. Antonyms: wordy, verbose, rambling.<|eos|>",
    "<|user|>What does the idiom 'break the ice' mean?<|eos|><|assistant|>It means to say or do something friendly to relieve tension and start a conversation in a new group.<|eos|>",
    "<|user|>Rewrite this informal note in formal English: 'Hey, send me the file asap thx.'<|eos|><|assistant|>Formal version: 'Dear colleague, could you please send me the file at your earliest convenience? Thank you.'<|eos|>",
    "<|user|>What is an Oxford comma and why is it used?<|eos|><|assistant|>The Oxford comma is the final comma before 'and' or 'or' in a list of three or more items, used to prevent ambiguity.<|eos|>",
    "<|user|>Correct the punctuation: 'Lets eat Grandma!'<|eos|><|assistant|>Corrected: 'Let's eat, Grandma!' The apostrophe forms 'let us', and the comma shows direct address.<|eos|>",
    "<|user|>Explain the past perfect tense with an example.<|eos|><|assistant|>The past perfect tense ('had' + past participle) describes an action completed before another past event: 'She had finished the book before the train arrived.'<|eos|>",
    "<|user|>What is a metaphor vs a simile?<|eos|><|assistant|>A simile compares two things using 'like' or 'as' ('brave as a lion'). A metaphor states one thing is another ('time is a river').<|eos|>",
    "<|user|>Summarize in one sentence: 'Reading daily expands vocabulary, improves concentration, and strengthens analytical thinking across subjects.'<|eos|><|assistant|>Summary: Daily reading builds vocabulary, focus, and critical thinking skills.<|eos|>",
    "<|user|>Give the plural forms of 'child', 'mouse', 'analysis', and 'leaf'.<|eos|><|assistant|>Children, mice, analyses, and leaves.<|eos|>",
    "<|user|>Which is correct: 'Between you and I' or 'Between you and me'?<|eos|><|assistant|>'Between you and me' is correct because 'between' is a preposition requiring the object pronoun 'me'.<|eos|>",
    "<|user|>Write a topic sentence for a paragraph about renewable energy.<|eos|><|assistant|>Renewable energy sources such as solar and wind provide sustainable electricity while reducing carbon emissions.<|eos|>",
    "<|user|>What is a run-on sentence and how do you fix it?<|eos|><|assistant|>A run-on sentence joins two independent clauses without proper punctuation. Fix it with a period, a semicolon, or a comma plus a conjunction.<|eos|>",
    "<|user|>Define 'ubiquitous' and use it in a sentence.<|eos|><|assistant|>'Ubiquitous' means present everywhere at once. Example: Smartphones have become ubiquitous in modern communication.<|eos|>",
    "<|user|>Proofread: 'Its important too check your work before submitting it.'<|eos|><|assistant|>Corrected: 'It's important to check your work before submitting it.' Use 'It's' (it is) and the infinitive marker 'to'.<|eos|>",
    "<|user|>What are comparative and superlative forms of 'good' and 'bad'?<|eos|><|assistant|>'Good' becomes 'better' and 'best'. 'Bad' becomes 'worse' and 'worst'.<|eos|>",
]

_ENGLISH_TELUGU_DOCS: list[str] = [
    "<|user|>Translate to Telugu: 'Hello, how are you?'<|eos|><|assistant|>Telugu: 'నమస్కారం, మీరు ఎలా ఉన్నారు?' (Namaskāram, mīru elā unnāru?)<|eos|>",
    "<|user|>Translate to Telugu: 'I am fine, thank you.'<|eos|><|assistant|>Telugu: 'నేను బాగున్నాను, ధన్యవాదాలు.' (Nēnu bāgunnānu, dhanyavādālu.)<|eos|>",
    "<|user|>Translate to Telugu: 'Good morning!'<|eos|><|assistant|>Telugu: 'శుభోదయం!' (Śubhōdayaṁ!)<|eos|>",
    "<|user|>Translate to Telugu: 'Good afternoon!'<|eos|><|assistant|>Telugu: 'శుభ మధ్యాహ్నం!' (Śubha madhyāhnaṁ!)<|eos|>",
    "<|user|>Translate to Telugu: 'Good evening!'<|eos|><|assistant|>Telugu: 'శుభ సాయంత్రం!' (Śubha sāyantraṁ!)<|eos|>",
    "<|user|>Translate to Telugu: 'Good night, sleep well.'<|eos|><|assistant|>Telugu: 'శుభ రాత్రి, బాగా నిద్రపోండి.' (Śubha rātri, bāgā nidrapōṇḍi.)<|eos|>",
    "<|user|>Translate to Telugu: 'Thank you very much for your help.'<|eos|><|assistant|>Telugu: 'మీ సహాయానికి చాలా ధన్యవాదాలు.' (Mī sahāyāniki cālā dhanyavādālu.)<|eos|>",
    "<|user|>Translate to Telugu: 'You are welcome.'<|eos|><|assistant|>Telugu: 'మీకు స్వాగతం.' / 'పర్వాలేదు.' (Mīku svāgataṁ / Parvālēdu.)<|eos|>",
    "<|user|>Translate to Telugu: 'What is your name?'<|eos|><|assistant|>Telugu: 'మీ పేరు ఏమిటి?' (Mī pēru ēmiṭi?)<|eos|>",
    "<|user|>Translate to Telugu: 'My name is NOVA.'<|eos|><|assistant|>Telugu: 'నా పేరు నోవా.' (Nā pēru NOVA.)<|eos|>",
    "<|user|>Translate to Telugu: 'Nice to meet you.'<|eos|><|assistant|>Telugu: 'మిమ్మల్ని కలవడం చాలా ఆనందంగా ఉంది.' (Mimmalni kalavaḍaṁ cālā ānandaṅgā undi.)<|eos|>",
    "<|user|>Translate to Telugu: 'Please help me.'<|eos|><|assistant|>Telugu: 'దయచేసి నాకు సహాయం చేయండి.' (Dayacēsi nāku sahāyaṁ cēyaṇḍi.)<|eos|>",
    "<|user|>Translate to Telugu: 'Please speak slowly.'<|eos|><|assistant|>Telugu: 'దయచేసి నెమ్మదిగా మాట్లాడండి.' (Dayacēsi nemmadigā māṭlāḍaṇḍi.)<|eos|>",
    "<|user|>Translate to Telugu: 'I do not understand.'<|eos|><|assistant|>Telugu: 'నాకు అర్థం కాలేదు.' (Nāku arthaṁ kālēdu.)<|eos|>",
    "<|user|>Translate to Telugu: 'Do you understand?'<|eos|><|assistant|>Telugu: 'మీకు అర్థమైందా?' (Mīku arthamaindā?)<|eos|>",
    "<|user|>Translate to Telugu: 'Yes, I understand clearly.'<|eos|><|assistant|>Telugu: 'అవును, నాకు స్పష్టంగా అర్థమైంది.' (Avunu, nāku spaṣṭaṅgā arthamaindi.)<|eos|>",
    "<|user|>Translate to Telugu: 'Excuse me, sorry.'<|eos|><|assistant|>Telugu: 'క్షమించండి.' (Kṣamin̄caṇḍi.)<|eos|>",
    "<|user|>Translate to Telugu: 'Where is the railway station?'<|eos|><|assistant|>Telugu: 'రైల్వే స్టేషన్ ఎక్కడ ఉంది?' (Railvē sṭēṣan ekkaḍa undi?)<|eos|>",
    "<|user|>Translate to Telugu: 'How much does this cost?'<|eos|><|assistant|>Telugu: 'దీని ధర ఎంత?' (Dīni dhara enta?)<|eos|>",
    "<|user|>Translate to Telugu: 'Please give me a glass of water.'<|eos|><|assistant|>Telugu: 'దయచేసి నాకు ఒక గ్లాసు నీళ్ళు ఇవ్వండి.' (Dayacēsi nāku oka glāsu nīḷḷu ivvaṇḍi.)<|eos|>",
    "<|user|>Translate to Telugu: 'I am hungry, the food is delicious.'<|eos|><|assistant|>Telugu: 'నాకు ఆకలిగా ఉంది, భోజనం చాలా రుచిగా ఉంది.' (Nāku ākaligā undi, bhōjanaṁ cālā rucigā undi.)<|eos|>",
    "<|user|>Translate to Telugu: 'What time is it right now?'<|eos|><|assistant|>Telugu: 'ఇప్పుడు సమయం ఎంత అయింది?' (Ippuḍu samayaṁ enta ayindi?)<|eos|>",
    "<|user|>Translate to Telugu: 'Today the weather is very nice.'<|eos|><|assistant|>Telugu: 'ఈరోజు వాతావరణం చాలా బాగుంది.' (Īrōju vātāvaraṇaṁ cālā bāgundi.)<|eos|>",
    "<|user|>Translate to Telugu: 'I am learning Telugu.'<|eos|><|assistant|>Telugu: 'నేను తెలుగు నేర్చుకుంటున్నాను.' (Nēnu Telugu nērcukuṇṭunnānu.)<|eos|>",
    "<|user|>Translate to Telugu: 'I like mathematics and science.'<|eos|><|assistant|>Telugu: 'నాకు గణితం మరియు విజ్ఞాన శాస్త్రం ఇష్టం.' (Nāku gaṇitaṁ mariyu vijñāna śāstraṁ iṣṭaṁ.)<|eos|>",
    "<|user|>Translate to Telugu: 'Artificial intelligence helps people learn faster.'<|eos|><|assistant|>Telugu: 'కృత్రిమ మేధస్సు ప్రజలు వేగంగా నేర్చుకోవడానికి సహాయపడుతుంది.' (Kr̥trima mēdhassu prajalu vēgaṅgā nērcukōvaḍāniki sahāyapaḍutundi.)<|eos|>",
    "<|user|>Translate to Telugu: 'I love my family and friends.'<|eos|><|assistant|>Telugu: 'నా కుటుంబం మరియు స్నేహితులు నాకు చాలా ఇష్టం.' (Nā kuṭuṁbaṁ mariyu snēhitulu nāku cālā iṣṭaṁ.)<|eos|>",
    "<|user|>Translate to Telugu: 'See you tomorrow!'<|eos|><|assistant|>Telugu: 'రేపు కలుద్దాం!' (Rēpu kaluddāṁ!)<|eos|>",
    "<|user|>Translate to Telugu: 'Where do you live?'<|eos|><|assistant|>Telugu: 'మీరు ఎక్కడ ఉంటారు?' (Mīru ekkaḍa uṇṭāru?)<|eos|>",
    "<|user|>Translate to Telugu: 'I live in Hyderabad.'<|eos|><|assistant|>Telugu: 'నేను హైదరాబాద్‌లో ఉంటాను.' (Nēnu Haidarābād‌lō uṇṭānu.)<|eos|>",
    "<|user|>Translate to Telugu: 'Can you explain this question step by step?'<|eos|><|assistant|>Telugu: 'మీరు ఈ ప్రశ్నను దశలవారీగా వివరించగలరా?' (Mīru ī praśnanu daśalavārīgā vivarin̄cagalarā?)<|eos|>",
    "<|user|>Translate to Telugu: 'Happy birthday and best wishes!'<|eos|><|assistant|>Telugu: 'జన్మదిన శుభాకాంక్షలు మరియు శుభ కోరికలు!' (Janmadina śubhākāṅkṣalu mariyu śubha kōrikalu!)<|eos|>",
    "<|user|>Translate numbers 1 to 10 into Telugu.<|eos|><|assistant|>Telugu numbers (1–10): 1 ఒకటి (okaṭi), 2 రెండు (reṇḍu), 3 మూడు (mūḍu), 4 నాలుగు (nālugu), 5 ఐదు (aidu), 6 ఆరు (āru), 7 ఏడు (ēḍu), 8 ఎనిమిది (enimidi), 9 తొమ్మిది (tommidi), 10 పది (padi).<|eos|>",
    "<|user|>Translate from Telugu to English: 'నమస్కారం, మీరు ఎలా ఉన్నారు?'<|eos|><|assistant|>English: 'Hello, how are you?'<|eos|>",
    "<|user|>Translate from Telugu to English: 'మీ సహాయానికి చాలా ధన్యవాదాలు.'<|eos|><|assistant|>English: 'Thank you very much for your help.'<|eos|>",
    "<|user|>Translate from Telugu to English: 'నేను తెలుగు నేర్చుకుంటున్నాను.'<|eos|><|assistant|>English: 'I am learning Telugu.'<|eos|>",
    "<|user|>Translate from Telugu to English: 'ఈరోజు వాతావరణం చాలా బాగుంది.'<|eos|><|assistant|>English: 'Today the weather is very nice.'<|eos|>",
    "<|user|>Translate from Telugu to English: 'నాకు గణితం మరియు విజ్ఞాన శాస్త్రం ఇష్టం.'<|eos|><|assistant|>English: 'I like mathematics and science.'<|eos|>",
]

_TRANSLATION_DOCS: list[str] = [
    "<|user|>Translate to Spanish: 'Hello, how are you today?'<|eos|><|assistant|>Spanish: 'Hola, ¿cómo estás hoy?'<|eos|>",
    "<|user|>Translate to Spanish: 'Thank you very much for your help.'<|eos|><|assistant|>Spanish: 'Muchas gracias por tu ayuda.'<|eos|>",
    "<|user|>Translate from Spanish to English: 'Buenos días, necesito aprender matemáticas.'<|eos|><|assistant|>English: 'Good morning, I need to learn mathematics.'<|eos|>",
    "<|user|>Translate to Spanish: 'Where is the train station?'<|eos|><|assistant|>Spanish: '¿Dónde está la estación de tren?'<|eos|>",
    "<|user|>Translate to French: 'Good morning, nice to meet you.'<|eos|><|assistant|>French: 'Bonjour, enchanté de faire votre connaissance.'<|eos|>",
    "<|user|>Translate to French: 'I would like a glass of water, please.'<|eos|><|assistant|>French: 'Je voudrais un verre d'eau, s'il vous plaît.'<|eos|>",
    "<|user|>Translate from French to English: 'La science et la technologie progressent rapidement.'<|eos|><|assistant|>English: 'Science and technology are advancing rapidly.'<|eos|>",
    "<|user|>Translate to French: 'See you tomorrow!'<|eos|><|assistant|>French: 'À demain !'<|eos|>",
    "<|user|>Translate to German: 'Good evening, can you help me?'<|eos|><|assistant|>German: 'Guten Abend, können Sie mir helfen?'<|eos|>",
    "<|user|>Translate to German: 'Thank you, have a great day.'<|eos|><|assistant|>German: 'Danke schön, ich wünsche Ihnen einen schönen Tag.'<|eos|>",
    "<|user|>Translate from German to English: 'Ich lerne jeden Tag neue Wörter.'<|eos|><|assistant|>English: 'I learn new words every day.'<|eos|>",
    "<|user|>Translate to Hindi: 'Hello, how are you?'<|eos|><|assistant|>Hindi: 'नमस्ते, आप कैसे हैं?' (Namaste, aap kaise hain?)<|eos|>",
    "<|user|>Translate to Hindi: 'Thank you for helping me learn.'<|eos|><|assistant|>Hindi: 'मेरी सीखने में मदद करने के लिए धन्यवाद।' (Meri seekhne mein madad karne ke liye dhanyavaad.)<|eos|>",
    "<|user|>Translate from Hindi to English: 'आज मौसम बहुत अच्छा है।'<|eos|><|assistant|>English: 'Today the weather is very nice.'<|eos|>",
    "<|user|>Translate to Japanese: 'Good morning, thank you very much.'<|eos|><|assistant|>Japanese: 'おはようございます、ありがとうございます。' (Ohayō gozaimasu, arigatō gozaimasu.)<|eos|>",
    "<|user|>Translate to Japanese: 'Excuse me, where is the library?'<|eos|><|assistant|>Japanese: 'すみません、図書館はどこですか？' (Sumimasen, toshokan wa doko desu ka?)<|eos|>",
    "<|user|>Translate from Japanese to English: '私はプログラミングと数学が好きです。'<|eos|><|assistant|>English: 'I like programming and mathematics.'<|eos|>",
    "<|user|>Translate to Portuguese: 'Hello, my name is NOVA.'<|eos|><|assistant|>Portuguese: 'Olá, meu nome é NOVA.'<|eos|>",
    "<|user|>Translate to Portuguese: 'Good night and see you soon.'<|eos|><|assistant|>Portuguese: 'Boa noite e até breve.'<|eos|>",
    "<|user|>Translate to Arabic: 'Peace be upon you, welcome!'<|eos|><|assistant|>Arabic: 'السلام عليكم، أهلاً وسهلاً!' (As-salāmu ʿalaykum, ahlan wa sahlan!)<|eos|>",
    "<|user|>Translate to Arabic: 'Thank you very much.'<|eos|><|assistant|>Arabic: 'شكراً جزيلاً.' (Shukran jazīlan.)<|eos|>",
    "<|user|>Translate 'artificial intelligence' into Telugu, Spanish, French, and German.<|eos|><|assistant|>Telugu: కృత్రిమ మేధస్సు (Kr̥trima mēdhassu). Spanish: inteligencia artificial. French: intelligence artificielle. German: künstliche Intelligenz.<|eos|>",
    "<|user|>Translate numbers 1 to 5 into Spanish and French.<|eos|><|assistant|>Spanish: uno, dos, tres, cuatro, cinco. French: un, deux, trois, quatre, cinq.<|eos|>",
    "<|user|>Translate 'Please speak slowly' into Telugu, Spanish, French, and German.<|eos|><|assistant|>Telugu: దయచేసి నెమ్మదిగా మాట్లాడండి. Spanish: Por favor, hable despacio. French: Parlez lentement, s'il vous plaît. German: Bitte sprechen Sie langsam.<|eos|>",
] + _ENGLISH_TELUGU_DOCS[:8]

_FOUNDATIONS_DOCS: list[str] = [
    (
        "<|system|>You are NOVA AI, an independent general-purpose AI assistant.<|eos|>"
        "<|user|>What is NOVA AI?<|eos|>"
        "<|assistant|>NOVA AI is an independently engineered general-purpose AI platform built from scratch using a decoder-only Transformer, custom Byte-Level BPE tokenizer, local training engine, symbolic math & translation modules, and internal tool execution runtime.<|eos|>"
    ),
    (
        "<|user|>Explain how a causal Transformer predicts the next token.<|eos|>"
        "<|assistant|>A causal Transformer converts input text into integer token IDs, looks up dense embedding vectors, applies RMSNorm and Rotary Positional Embeddings, and runs Grouped-Query Self-Attention with an upper-triangular causal mask so each token only attends to earlier tokens. After SwiGLU feed-forward layers, the final hidden vector projects onto the vocabulary to produce probabilities for the next token.<|eos|>"
    ),
    (
        "<|user|>Write a Python function to compute Fibonacci numbers iteratively.<|eos|>"
        "<|assistant|>```python\ndef fibonacci(n: int) -> int:\n    if n < 0:\n        raise ValueError('n must be non-negative')\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```<|eos|>"
    ),
    (
        "<|user|>How does AdamW differ from standard SGD?<|eos|>"
        "<|assistant|>AdamW maintains per-parameter exponential moving averages of the first moment (mean gradient) and second moment (uncentered gradient variance) while decoupling L2 weight decay from the adaptive gradient step.<|eos|>"
    ),
    (
        "<|user|>Write a binary search function in Python with type hints.<|eos|>"
        "<|assistant|>```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```<|eos|>"
    ),
    (
        "<|user|>Why is gradient clipping used during Transformer training?<|eos|>"
        "<|assistant|>Gradient clipping rescales parameter gradients when their global L2 norm exceeds a threshold such as 1.0. This prevents occasional sharp loss spikes from destabilizing AdamW momentum estimates.<|eos|>"
    ),
    (
        "<|user|>Explain the difference between short-term and long-term memory in AI agents.<|eos|>"
        "<|assistant|>Short-term memory holds the active conversation window and immediate task scratchpad. Long-term memory persists user-approved preferences, project decisions, and indexed documents in a searchable database across sessions.<|eos|>"
    ),
    (
        "<|user|>Write a JavaScript function that deduplicates an array while preserving order.<|eos|>"
        "<|assistant|>```javascript\nexport function uniqueOrdered(items) {\n  return [...new Set(items)];\n}\n```<|eos|>"
    ),
    (
        "<|user|>What is Grouped-Query Attention (GQA)?<|eos|>"
        "<|assistant|>Grouped-Query Attention partitions query heads into groups that share a smaller number of key and value heads. This preserves multi-head expressiveness while shrinking the inference KV cache proportionally.<|eos|>"
    ),
    (
        "<|user|>How should untrusted generated code be executed?<|eos|>"
        "<|assistant|>Untrusted generated code should always run inside an isolated sandbox with strict CPU, memory, filesystem confinement, execution timeouts, and disabled network egress rather than directly on the host operating system.<|eos|>"
    ),
]

_PYTHON_DOCS: list[str] = [
    (
        "<|user|>Write a Python LRU cache or memoized factorial.<|eos|>"
        "<|assistant|>```python\nfrom functools import lru_cache\n\n@lru_cache(maxsize=128)\ndef factorial(n: int) -> int:\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)\n```<|eos|>"
    ),
    (
        "<|user|>How do you sort a list of dictionaries by a key in Python?<|eos|>"
        "<|assistant|>```python\nsorted_items = sorted(items, key=lambda row: row['score'], reverse=True)\n```<|eos|>"
    ),
    (
        "<|user|>Write a Python function to check whether a string is a palindrome.<|eos|>"
        "<|assistant|>```python\ndef is_palindrome(text: str) -> bool:\n    cleaned = [ch.lower() for ch in text if ch.isalnum()]\n    return cleaned == cleaned[::-1]\n```<|eos|>"
    ),
    (
        "<|user|>Write a unit test using unittest for an add function.<|eos|>"
        "<|assistant|>```python\nimport unittest\n\ndef add(a: int, b: int) -> int:\n    return a + b\n\nclass TestMath(unittest.TestCase):\n    def test_add(self) -> None:\n        self.assertEqual(add(2, 3), 5)\n```<|eos|>"
    ),
]

_MULTI_DOMAIN_CURRICULUM_DOCS: list[str] = (
    _BASIC_CONVERSATIONS_DOCS
    + _MATH_DOCS
    + _ENGLISH_DOCS
    + _TRANSLATION_DOCS
    + _FOUNDATIONS_DOCS
)

_CHATGPT_OMNI_DOCS: list[str] = (
    _BASIC_CONVERSATIONS_DOCS
    + _GENERAL_KNOWLEDGE_DOCS
    + _MATH_DOCS
    + _ADVANCED_MATH_DOCS
    + _ENGLISH_DOCS
    + _ENGLISH_TELUGU_DOCS
    + _TRANSLATION_DOCS
    + _FOUNDATIONS_DOCS
    + _PYTHON_DOCS
)

DATASET_CORPORA: dict[str, list[str]] = {
    "nova_basic_conversations": _BASIC_CONVERSATIONS_DOCS,
    "nova_general_knowledge": _GENERAL_KNOWLEDGE_DOCS,
    "nova_math_reasoning": _MATH_DOCS,
    "nova_advanced_math": _ADVANCED_MATH_DOCS,
    "nova_english_language": _ENGLISH_DOCS,
    "nova_english_telugu": _ENGLISH_TELUGU_DOCS,
    "nova_translation_multilingual": _TRANSLATION_DOCS,
    "nova_multi_domain_curriculum": _MULTI_DOMAIN_CURRICULUM_DOCS,
    "nova_chatgpt_omni_curriculum": _CHATGPT_OMNI_DOCS,
    "nova_core_foundations": _FOUNDATIONS_DOCS + _MATH_DOCS[:4],
    "nova_python_coding": _PYTHON_DOCS,
}

STARTER_DATASETS: dict[str, dict[str, Any]] = {
    "nova_basic_conversations": {
        "name": "Stage 1 · Basic Conversations & Everyday Dialogue",
        "license": "Apache-2.0 (Project Authored)",
        "domain": "conversations",
        "examples": len(_BASIC_CONVERSATIONS_DOCS),
        "file": "datasets/basic_conversations.jsonl",
        "description": "Greetings, polite small talk, clarifying questions, emotional support, and helpful everyday assistant turns.",
    },
    "nova_general_knowledge": {
        "name": "Stage 2 · General Knowledge (Science, Tech, History & World)",
        "license": "Apache-2.0 (Project Authored)",
        "domain": "general_knowledge",
        "examples": len(_GENERAL_KNOWLEDGE_DOCS),
        "file": "datasets/general_knowledge.jsonl",
        "description": "Encyclopedic Q&A covering physics, biology, chemistry, space, geography, history, computers, AI, and economics.",
    },
    "nova_math_reasoning": {
        "name": "Stage 3 · Basic & Intermediate Maths (Arithmetic & Algebra)",
        "license": "Apache-2.0 (Project Authored)",
        "domain": "maths",
        "examples": len(_MATH_DOCS),
        "file": "datasets/maths.jsonl",
        "description": "Step-by-step arithmetic, percentages, fractions, linear equations, geometry, and probability.",
    },
    "nova_advanced_math": {
        "name": "Stage 4 · Advanced Maths (Calculus, Linear Algebra & Number Theory)",
        "license": "Apache-2.0 (Project Authored)",
        "domain": "advanced_math",
        "examples": len(_ADVANCED_MATH_DOCS),
        "file": "datasets/advanced_math.jsonl",
        "description": "Derivatives, integrals, limits, Taylor series, Euler identity, matrix determinants, eigenvalues, Bayes theorem, and series.",
    },
    "nova_english_language": {
        "name": "Stage 5 · English Grammar, Writing & Comprehension",
        "license": "Apache-2.0 (Project Authored)",
        "domain": "english",
        "examples": len(_ENGLISH_DOCS),
        "file": "datasets/english.jsonl",
        "description": "Grammar correction, parts of speech, active/passive voice, punctuation, synonyms/antonyms, idioms, and summarization.",
    },
    "nova_english_telugu": {
        "name": "Stage 6 · English ↔ Telugu Translation (తెలుగు + Transliteration)",
        "license": "Apache-2.0 (Project Authored)",
        "domain": "english_telugu",
        "examples": len(_ENGLISH_TELUGU_DOCS),
        "file": "datasets/english_telugu.jsonl",
        "description": "Bidirectional English-Telugu UTF-8 script and phonetic pairs for greetings, travel, daily conversation, study, numbers, and tech.",
    },
    "nova_translation_multilingual": {
        "name": "Multilingual Translation (TE, ES, FR, DE, HI, JA, PT, AR)",
        "license": "Apache-2.0 (Project Authored)",
        "domain": "translation",
        "examples": len(_TRANSLATION_DOCS),
        "file": "datasets/translation.jsonl",
        "description": "Bidirectional UTF-8 translation pairs between English and Telugu, Spanish, French, German, Hindi, Japanese, Portuguese, and Arabic.",
    },
    "nova_chatgpt_omni_curriculum": {
        "name": "Stage 7 · Omni Assistant Curriculum (All Domains Unified)",
        "license": "Apache-2.0 (Project Authored)",
        "domain": "omni_unified",
        "examples": len(_CHATGPT_OMNI_DOCS),
        "file": "datasets/chatgpt_omni_curriculum.jsonl",
        "description": "Complete ChatGPT-style omni dataset uniting Conversations, General Knowledge, Basic/Advanced Math, English, English-Telugu, Multilingual & Code.",
    },
    "nova_multi_domain_curriculum": {
        "name": "Unified Multi-Domain Replay (Conv + Math + English + Translate)",
        "license": "Apache-2.0 (Project Authored)",
        "domain": "unified",
        "examples": len(_MULTI_DOMAIN_CURRICULUM_DOCS),
        "file": "datasets/multi_domain_curriculum.jsonl",
        "description": "Combined progressive corpus merging conversations, maths, English, translation, and Transformer foundations.",
    },
    "nova_core_foundations": {
        "name": "NOVA Core Foundations (Language, Math, Code & Reasoning)",
        "license": "Apache-2.0 (Project Authored)",
        "domain": "foundations",
        "examples": len(_FOUNDATIONS_DOCS) + 4,
        "file": "datasets/core_foundations.jsonl",
        "description": "Balanced starter corpus containing natural language explanations, Python/JS code patterns, arithmetic, and architecture Q&A.",
    },
    "nova_python_coding": {
        "name": "NOVA Python & Algorithms Corpus",
        "license": "Apache-2.0 (Project Authored)",
        "domain": "coding",
        "examples": len(_PYTHON_DOCS),
        "file": "datasets/python_coding.jsonl",
        "description": "Focused Python functions, docstrings, unit tests, memoization, and algorithms.",
    },
}


def export_datasets_to_disk(repo_root: str | Path) -> list[dict[str, Any]]:
    """Write all curated corpora as inspectable UTF-8 JSONL files under nova_ai/datasets/."""
    root = Path(repo_root)
    out_summary: list[dict[str, Any]] = []
    for ds_id, meta in STARTER_DATASETS.items():
        rel = meta["file"]
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        texts = DATASET_CORPORA[ds_id]
        lines = [
            json.dumps({"id": f"{ds_id}_{idx + 1:03d}", "domain": meta["domain"], "text": doc}, ensure_ascii=False)
            for idx, doc in enumerate(texts)
        ]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out_summary.append({"dataset_id": ds_id, "path": str(target), "records": len(lines)})
    return out_summary


def get_dataset_texts(dataset_id: str, extra_dir: Path | None = None) -> list[str]:
    """Return curated or custom ingested texts for training."""
    if dataset_id in DATASET_CORPORA:
        return list(DATASET_CORPORA[dataset_id])

    # Auto-resolve custom ingested dataset under nova_ai/datasets/custom/<dataset_id>.jsonl
    default_custom_file = Path(__file__).resolve().parents[3] / "datasets" / "custom" / f"{dataset_id}.jsonl"
    if default_custom_file.exists():
        docs: list[str] = []
        for line in default_custom_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line:
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("text"):
                    docs.append(str(obj["text"]))
        if docs:
            return docs

    if extra_dir is not None and extra_dir.exists():
        docs = []
        for p in sorted(extra_dir.glob("*.txt")) + sorted(extra_dir.glob("*.jsonl")):
            if p.suffix == ".jsonl":
                for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        if isinstance(obj, dict) and obj.get("text"):
                            docs.append(str(obj["text"]))
            else:
                content = p.read_text(encoding="utf-8", errors="replace").strip()
                if content:
                    docs.append(content)
        if docs:
            return docs
    raise ValueError(f"Unknown dataset '{dataset_id}'.")
