# NEXUS evidence selection test

Input: “The clinic called. The results came back normal. I finally got a full night's sleep.”

Expected emotion: relief.

| Test example | Expected behavior | What NEXUS did | Result |
|---|---|---|---|
| A. A person slept after taking medication. | Skip this example because it gives no sign of relief. | Predicted relief, then displayed the full tweet when the short quote failed verification. | Weak evidence selected |
| B. A missing cat came home. | Cite the words that express relief. | Predicted relief and quoted “I can finally stop worrying.” | Correct evidence selected |

NEXUS predicted relief in both runs. It chose appropriate supporting evidence in one of the two cases.