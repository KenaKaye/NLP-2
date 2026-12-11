# Task 4: tagger demonstration on sentences not in WIC

Produced by `python "Task 4/tagger.py" --demo` from `Task 4/demo_sentences.txt`. The sentences were written for this demo. Each tokenised sentence was compared with all 8,078 WIC sentences (train, validation and test); none matches.

Words marked **<UNK>** are outside the training vocabulary; the column *HMM symbol* shows the unknown-word class they were mapped to.

## Input 1

`ተማሪዎቹ ዛሬ ጠዋት ወደ ትምህርት ቤት በእግር ሄዱ።`

| Word | Predicted tag | Vocabulary | HMM symbol |
| --- | --- | --- | --- |
| ተማሪዎቹ | N | known | ተማሪዎቹ |
| ዛሬ | ADV | known | ዛሬ |
| ጠዋት | N | **<UNK>** | <UNK:ጠ_> |
| ወደ | PREP | known | ወደ |
| ትምህርት ቤት | N | known | ትምህርት ቤት |
| በእግር | NP | **<UNK>** | <UNK:በ_ር> |
| ሄዱ | N | **<UNK>** | <UNK:ሄ_> |
| ። | PUNC | known | ። |

Log score: `-62.1427`

## Input 2

`የአዲስ አበባ ከተማ አስተዳደር በከተማዋ አዲስ መንገድ መገንባት ጀመረ።`

| Word | Predicted tag | Vocabulary | HMM symbol |
| --- | --- | --- | --- |
| የአዲስ አበባ | NP | known | የአዲስ አበባ |
| ከተማ | N | known | ከተማ |
| አስተዳደር | N | known | አስተዳደር |
| በከተማዋ | NP | known | በከተማዋ |
| አዲስ | ADJ | known | አዲስ |
| መንገድ | N | known | መንገድ |
| መገንባት | VN | known | መገንባት |
| ጀመረ | V | known | ጀመረ |
| ። | PUNC | known | ። |

Log score: `-63.8956`

## Input 3

`ገበሬዎች በዚህ ዓመት ጥሩ ዝናብ በማግኘታቸው ደስተኞች ናቸው ።`

| Word | Predicted tag | Vocabulary | HMM symbol |
| --- | --- | --- | --- |
| ገበሬዎች | N | known | ገበሬዎች |
| በዚህ | PRONP | known | በዚህ |
| ዓመት | N | **<UNK>** | <UNK> |
| ጥሩ | ADJ | known | ጥሩ |
| ዝናብ | N | known | ዝናብ |
| በማግኘታቸው | NP | **<UNK>** | <UNK:በ_ው> |
| ደስተኞች | N | **<UNK>** | <UNK:ደ_> |
| ናቸው | V | known | ናቸው |
| ። | PUNC | known | ። |

Log score: `-69.0181`

## Input 4

`ዶክተሩ ለታካሚዎቹ፣ "መድኃኒቱን በየቀኑ ውሰዱ" ብሎ መከራቸው።`

| Word | Predicted tag | Vocabulary | HMM symbol |
| --- | --- | --- | --- |
| ዶክተሩ | N | known | ዶክተሩ |
| ለታካሚዎቹ | NP | **<UNK>** | <UNK:ለ_ቹ> |
| ፣ | PUNC | known | ፣ |
| " | PUNC | known | " |
| መድኃኒቱን | N | **<UNK>** | <UNK:መ_ን> |
| በየቀኑ | NP | known | በየቀኑ |
| ውሰዱ | N | **<UNK>** | <UNK:ው_> |
| " | PUNC | known | " |
| ብሎ | VP | known | ብሎ |
| መከራቸው | V | **<UNK>** | <UNK:መ_ው> |
| ። | PUNC | known | ። |

Log score: `-90.7815`

## Input 5

`ኢትዮጵያ በ2025 ከ300 ሺህ ቶን በላይ ቡና ወደ ውጭ ሀገራት ልካለች።`

| Word | Predicted tag | Vocabulary | HMM symbol |
| --- | --- | --- | --- |
| ኢትዮጵያ | N | known | ኢትዮጵያ |
| በ2025 | NUMP | **<UNK>** | <UNK:በ+digit> |
| ከ300 | NUMP | known | ከ300 |
| ሺህ | N | **<UNK>** | <UNK> |
| ቶን | N | known | ቶን |
| በላይ | PREP | known | በላይ |
| ቡና | N | known | ቡና |
| ወደ | PREP | known | ወደ |
| ውጭ | N | known | ውጭ |
| ሀገራት | N | **<UNK>** | <UNK:ሀ_> |
| ልካለች | V | **<UNK>** | <UNK:ል_> |
| ። | PUNC | known | ። |

Log score: `-90.5712`

## Input 6

`እናቴ ትናንት ማታ ጣፋጭ ዳቦ ጋገረች ። ልጆቿም በደስታ በሉት!`

Sentence 1:

| Word | Predicted tag | Vocabulary | HMM symbol |
| --- | --- | --- | --- |
| እናቴ | N | **<UNK>** | <UNK:እ_> |
| ትናንት | ADV | known | ትናንት |
| ማታ | VN | **<UNK>** | <UNK:ማ_> |
| ጣፋጭ | N | **<UNK>** | <UNK> |
| ዳቦ | N | **<UNK>** | <UNK:ዳ_> |
| ጋገረች | V | **<UNK>** | <UNK:ጋ_> |
| ። | PUNC | known | ። |

Log score: `-51.6966`

Sentence 2:

| Word | Predicted tag | Vocabulary | HMM symbol |
| --- | --- | --- | --- |
| ልጆቿም | N | **<UNK>** | <UNK:ል_> |
| በደስታ | ADV | known | በደስታ |
| በሉት | NP | **<UNK>** | <UNK:በ_ት> |
| ! | PUNC | known | ! |

Log score: `-38.5377`

**Totals:** 6 inputs, 60 tokens, 21 unknown (35.0%).
