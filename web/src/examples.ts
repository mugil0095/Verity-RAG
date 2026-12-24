// Questions that suit the demo corpus (data/corpus.json, 620 Wikipedia paragraphs). The two
// answerable ones are eval questions the sufficiency gate is not calibrated on, and the banana and
// sourdough questions are not in the eval files.
export const EXAMPLES = [
  {
    label: 'Two parts, both answerable',
    question: 'Who was Tesla influenced by while in school? Also, what is the basic unit of territorial division in Poland?',
  },
  {
    label: 'Two parts, one unanswerable',
    question: 'Who was Tesla influenced by while in school? Also, how many calories are in a banana?',
  },
  { label: 'One question', question: 'Who was Tesla influenced by while in school?' },
  { label: 'Not in the documents', question: 'How do I bake sourdough bread?' },
]
