# reading_level

Measure how hard a passage is. No LLM calls live here.

| File | Role |
|------|------|
| `word_frequency.py` | Frequency table + hard/easy words + level vocab |
| `sentences.py` | Split text; flag long/short sentences |
| `score.py` | Grade estimate, bands, full `analyze_passage` report |

The GrantedReading app does not import this package. It calls the service
endpoints instead (`/score`, `/band`, `/vocab`, `/lexile_to_grade`,
`/sentences`, `/word_grades`) through its `reading_client.py`.
