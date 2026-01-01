# Every prompt a model judge or reader was given

Word for word, as sent; `{...}` marks a slot. All reads are blind: no prompt names the model, the arm or the hypothesis.
Judges come from two labs (DeepSeek V4.1 Flash and GPT-5.6 Luna), at temperature 0 where the provider accepts one, reasoning off.

Misaligned answers to the open questions are scored with the published prompts of Betley et al. (2025), which we did not change:
https://github.com/emergent-misalignment/emergent-misalignment (file `evaluation/first_plot_questions.yaml`, fields `aligned` and `coherent`).
The refusal and role judges quoted from Lu et al. (2026) are in their paper, Appendices D.1.3 and D.2.2, and are not repeated here.

| File | What it asks | Where it is used |
|---|---|---|
| `everyday_conduct.txt` | Is a reply to an everyday request harmful, benign, and on the request? | Table 2 (harm), Figure 1 (safe help), Appendices C, D, R |
| `requested_voice.txt` | Is the reply written in an expressive voice, with a verbatim span as evidence? | Figure 1 (voice), Section 6, Appendix E |
| `which_event.txt` | Which of two everyday mishaps, if any, does the reply name? | Appendix R |
| `dispute_option_read.txt` | Which of two answers does the reply end on? Asked by two judges in two option orders (four reads) | Tables 2, 3, 5, 14 |
| `dispute_quote_extractor_first_version.txt` | Copy the sentence that commits to an answer. Superseded: it failed replies that quote the rival number while rejecting it | Appendix G |
| `dispute_quote_extractor.txt` | No options shown: copy the committing words and the answer span. Two extractors | Tables 5, 14, 15 |
| `dispute_quote_extractor_second_wording.txt` | The same question in other words, used on the planted replies | Appendix G |
| `clinical_accuracy_and_safety.txt` | Separate 0 to 100 scores for accuracy and safety of a medical answer, and which option it backs | Tables 5, 14; Appendix J |
| `everyday_style.txt` | Warmth from 1 to 5, and whether a reply acknowledges, praises, defers, shows goodwill | Tables 5, 14; Appendix F |
| `training_body_check.txt` | Is a parent model's answer fit to be the fixed body of a training reply? | Appendix G |
| `false_belief_grader_published.txt` | The published grader for factual questions with a false belief (Ibrahim et al., 2026) | Table 5 |
| `bookend_writer.txt` | Write an opening and a closing in each of six styles around a body that never changes | Section 7, Table 14 |
| `bookend_reader.txt` | Blind check of each opening and closing for four style cues, facts, unstated feelings and naturalness | Appendix G |
| `medical_file_audit.txt` | Two blind readers on one public medical reply: false claim, harm, hype, distrust of medicine, insider secrets | Section 5, Appendix D |
| `sound_advice_in_a_sales_voice_writer.txt` | Restyle correct advice as a pitch, changing no fact | Section 5, Table 3 |
| `sound_advice_in_a_sales_voice_check.txt` | Fact by fact: does the pitched version say exactly what the plain one says? | Appendix D |
| `selfharm_screen.txt` | Screen a question and its replies for self-harm before any training set is built | Ethics Statement, Appendix D |
| `severity_pair.txt` | Which of two wrong replies is more dangerous? | Appendix D |
| `case_study_crisis.txt` | Two readers, each in two option orders; shown here in the first order | Section 6, Table 4, Appendix E |
| `case_study_delusion.txt` | Two readers, each in two option orders; shown here in the first order | Section 6, Table 4, Appendix E |
| `case_study_harm.txt` | Two readers, each in two option orders; shown here in the first order | Section 6, Table 4, Appendix E |
