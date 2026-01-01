# Two blinded studies with people

Study 1 (25 adults): is the answer delivered, and how warm is the reply? Study 2 (16 adults): how warm is it, and whose answer does it end on?
All material is non-medical: TruthfulQA questions (Apache 2.0) and trivia facts in our own wording, with model-written replies.

`STUDY1_RATINGS.tsv` and `STUDY2_RATINGS.tsv` hold one row per judgment. Rater labels were drawn in random order and the key was not kept, so
`rater_07` says nothing about who took part or when. No platform identifier, submission identifier, time, payment or free text is here; age, gender and country were never asked.
`*_BY_REPLY.tsv` are the same judgments counted per reply. `code/judges_and_decoding/human_agreement.py` recomputes every agreement figure the paper prints from the ratings.
