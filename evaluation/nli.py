from transformers import pipeline


class Nli:
    def __init__(self, config: dict):
        self.model = config['nli']['model']
        self.nli_pipeline = pipeline('text-classification',
                                     model=self.model,
                                     device=-1,
                                     truncation=True,
                                     max_length=512)

    def compute_nli(self, contexts: list, responses: list) -> list:
        pairs = [{'text': c, 'text_pair': r}
                 for c, r in zip(contexts, responses)]
        results = self.nli_pipeline(pairs, batch_size=32)

        scores = []
        for res in results:
            label = res['label'].upper()
            score = res['score']
            if label == 'ENTAILMENT':
                scores.append(score)
            elif label == 'CONTRADICTION':
                scores.append(-score)
            else:
                scores.append(0.0)
        return scores
