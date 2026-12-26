"""Retrieve English paper evidence on CPU. Never execute model code or approve training."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

from paper_analysis import AREAS, read_paper
from task_input import InputProblem, load_plan

REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
FILE_PINS = {
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "model_quint8_avx2.onnx": "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9",
}
SHORTLIST = 12
DISPLAY = 3
MAX_LENGTH = 512
STOP = frozenset("""
a an the of for to about and or is are be on was were in with does do did at have has had which
how who when where what why this that these those their it its as by from into they can could
would should will there if been using used use paper authors
""".split())


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC",s).replace("\u00ad","").split())


def terms(s):
    return [w for w in re.findall(r"[a-z0-9]+", normalize(s).casefold()) if w not in STOP]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


@dataclass(frozen=True)
class Passage:
    page: int
    offset: int
    text: str


def windows(pages):
    """Keep PDF page numbers and zero-based word offsets in the normalized text."""
    for page, raw in enumerate(pages,1):
        words = normalize(raw).split()
        for start in range(0,len(words),96):
            yield Passage(page,start," ".join(words[start:start+130]))
            if start+130 >= len(words):
                break


class Index:
    def __init__(self,texts):
        self.texts = list(texts)
        if not self.texts:
            raise ValueError("No readable paragraphs in the document")
        self.counts = [Counter(terms(s)) for s in self.texts]
        self.df = Counter(w for row in self.counts for w in row)
        lengths = [row.total() for row in self.counts]
        mean = max(sum(lengths)/len(lengths),1e-9)
        self.penalties = [1.2*(.25+.75*n/mean) for n in lengths]

    def shortlist(self,question):
        n = len(self.texts)
        ids = {w:math.log1p((n-self.df[w]+.5)/(self.df[w]+.5))
               for w in dict.fromkeys(terms(question)) if self.df[w]}
        scores = [sum(idf*2.2*row[w]/(row[w]+scale) for w,idf in ids.items() if w in row)
                  for row,scale in zip(self.counts,self.penalties)]
        return sorted(range(n),key=lambda i:(-scores[i],i))[:SHORTLIST], scores


class CrossEncoder:
    """Fixed, hash-checked MiniLM ONNX model. Run a single pair per CPU call."""
    def __init__(self,folder,*,threads=3):
        if type(threads) is not int or threads not in range(1,17):
            raise ValueError("Please use 1 to 16 CPU threads")
        for name,expected in FILE_PINS.items():
            if sha(folder/name) != expected:
                raise ValueError("Incorrect MiniLM file: "+name)
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.query_tokenizer = Tokenizer.from_file(str(folder/"tokenizer.json"))
        self.query_tokenizer.no_truncation()
        self.tokenizer = Tokenizer.from_file(str(folder/"tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH,strategy="only_second")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(folder/"model_quint8_avx2.onnx"),
                                            sess_options=options,providers=["CPUExecutionProvider"])
        self.pairs = self.truncated = 0

    def score(self,question,passage):
        import numpy as np
        if len(self.query_tokenizer.encode(question,add_special_tokens=False).ids)>MAX_LENGTH-4:
            raise ValueError("Please shorten the question before reranking")
        enc = self.tokenizer.encode(question,passage)
        self.pairs += 1
        self.truncated += int(bool(enc.overflowing))
        inputs = {"input_ids": enc.ids, "attention_mask": enc.attention_mask,
                  "token_type_ids": enc.type_ids}
        score = float(self.session.run(["logits"], {k:np.asarray([v],dtype=np.int64)
                                                 for k,v in inputs.items()})[0][0,0])
        if not math.isfinite(score):
            raise ValueError("Non-finite ranking score")
        return score


def rank(index, question, encoder=None):
    if not question.strip():
        raise ValueError("Provide a question")
    pool, lexical = index.shortlist(question)
    if encoder is None:
        return pool, pool[:], lexical, {}
    logits = {i:encoder.score(question,index.texts[i]) for i in pool}
    # A tie retains the original lexical ordering.
    return pool, sorted(pool,key=lambda i:-logits[i]), lexical, logits


def default_questions(experiment):
    """Generic first-pass review prompts. No reference solutions or document labels."""
    method,dataset = experiment["method"],experiment["dataset"]
    return [
        f"What is the core mechanism of {method} and how does its architecture work?",
        f"How does {method} transform the input into the output?",
        f"Which objective and loss functions are used to train {method}?",
        f"Which training settings and hyperparameters are used on {dataset}?",
        f"How are data split and predictions evaluated on {dataset}?",
    ]


def locate_draft(draft,pages,retrieved):
    """Check an existing draft AFTER ranking. Never turn a text match into approval."""
    if not isinstance(draft,dict):
        raise ValueError("Expected a JSON draft")
    if "mechanisms" in draft:
        items=draft["mechanisms"]
        if not isinstance(items,list) or not items:
            raise ValueError("Missing mechanisms")
        points=[(f"mechanism_{i}",item) for i,item in enumerate(items,1)]
    elif all(key in draft for key in AREAS):
        points=[(key,draft[key]) for key in AREAS]
    else:
        raise ValueError("Expected a paper analysis draft or a mechanism list")
    body=[normalize(s).casefold() for s in pages]
    rows=[]
    for key,item in points:
        if (not isinstance(item,dict) or type(item.get("page")) is not int
                or not isinstance(item.get("anchor"),str) or not item["anchor"].strip()):
            raise ValueError("Invalid page or anchor in "+key)
        page=item["page"]
        phrase=normalize(item["anchor"]).casefold()
        found=[i for i,text in enumerate(body,1) if phrase and phrase in text]
        candidates=[(i,r["final_rank"]) for i,q in enumerate(retrieved,1) for r in q["candidates"]
                    if phrase and page==r["page"] and phrase in r["text"].casefold()]
        if page not in found:
            state="check_page" if found else "missing"
        elif candidates:
            state="in_shortlist"
        else:
            state="full_text_only"
        rows.append(dict(key=key,page=page,anchor=item["anchor"],state=state,
                         matched_pages=found,question_and_rank=candidates,
                         claim=item.get("claim",item.get("requirement")),
                         proposed_check=item.get("counterexample",item.get("probe")),
                         semantic_review_required=True))
    return rows


def full_rank(index,question,encoder,models=None):
    """Compare all passages, keeping both source scores for inspection."""
    if not question.strip() or encoder is None:
        raise ValueError("Full-paper scoring requires a question and the pinned MiniLM model")
    if models is not None and len(index.texts)>4096:
        raise ValueError("Too many passages for the document-level ranker")
    _,lexical=index.shortlist(question)
    pool=sorted(range(len(lexical)),key=lambda i:(-lexical[i],i))
    logits=[encoder.score(question,s) for s in index.texts]
    if models is None:
        return pool,sorted(pool,key=lambda i:-logits[i]),lexical,logits,None
    from paperflow.quality import reranking
    fusion=reranking.predict(models,reranking.features(index,question,lexical,logits))
    return pool,reranking.ranked(lexical,fusion),lexical,logits,fusion


def combine_orders(lexical,semantic):
    """Reciprocal rank fusion, using one-based ranks and lexical tie order."""
    n=len(lexical)
    if n!=len(semantic) or set(semantic)!=set(lexical) or len(set(lexical))!=n:
        raise ValueError("RRF expects the same complete candidate set twice")
    r={j:1/(60+i) for i,j in enumerate(lexical,1)}
    for i,j in enumerate(semantic,1):
        r[j]+=1/(60+i)
    return sorted(lexical,key=lambda j:-r[j])


def allocate(orders,k=DISPLAY):
    """Round-robin allocation for one paper. Reuse only when all windows are exhausted."""
    seen=set()
    result=[[] for _ in orders]
    for _ in range(k):
        for row,order in zip(result,orders,strict=True):
            j=next((i for i in order if i not in seen),None)
            if j is None:
                j=next((i for i in order if i not in row),None)
            if j is not None:
                row.append(j)
                seen.add(j)
    return result


def search(card,questions=None,model_dir=None,review=None,*,full=False,ranker=None,combine=False,diverse=False):
    if combine and ranker is not None:
        raise ValueError("Choose either fixed rank fusion or a trained ranker")
    full=full or combine
    if (full or ranker is not None) and model_dir is None:
        raise ValueError("Provide --model-dir for whole-document ranking")
    models=None
    if ranker is not None:
        from paperflow.quality.reranking import restore
        models=restore(ranker)
        full=True
    task = load_plan(card)
    pages = read_paper(task)
    passages = list(windows(pages))
    index = Index(p.text for p in passages)
    encoder = (CrossEncoder(model_dir,threads=1) if full else
               CrossEncoder(model_dir) if model_dir is not None else None)
    report = dict(task_id=task.task_id,stage="paper_evidence",status="needs_review",
                  paper_sha256=sha(task.paper_path),card_sha256=sha(card),
                  page_count=len(pages),passage_count=len(passages),training_authorized=False,
                  ranking="bm25_minilm" if encoder else "bm25",model_revision=REVISION if encoder else None,
                  remote_calls=0,questions=[])
    if full:
        report["ranking"]="document_"+models[0].kind if models is not None else "minilm_all"
        if combine:
            report["ranking"]="rrf"
        report["reranker_sha256"]=sha(ranker) if models is not None else None
    if diverse:
        report["deduplicate_questions"]=True
    decisions=[]
    for q in questions or default_questions(task.experiment):
        if not terms(q):
            raise ValueError("This pilot expects an English question with content words")
        fusion=None
        if full:
            pool,order,lexical,logits,fusion=full_rank(index,q,encoder,models)
            if combine:
                order=combine_orders(pool,order)
        else:
            pool,order,lexical,logits=rank(index,q,encoder)
        decisions.append((q,pool,order,lexical,logits,fusion))
    orders=[d[2] for d in decisions]
    shown=allocate(orders) if diverse else [o[:DISPLAY] for o in orders]
    for (q,pool,order,lexical,logits,fusion),chosen in zip(decisions,shown,strict=True):
        def record(i):
            p = passages[i]
            item=dict(page=p.page,start_word=p.offset,text=p.text,
                        lexical_rank=pool.index(i)+1,final_rank=chosen.index(i)+1,
                        bm25=round(lexical[i],6),
                        relevance_logit=round(logits[i],6) if logits else None)
            if fusion is not None:
                item["fusion_score"]=round(fusion[i],6)
            if diverse:
                item["ranking_before_allocation"]=order.index(i)+1
            return item
        report["questions"].append(dict(question=q,has_term_match=lexical[pool[0]]>0,
                                         candidates=[record(i) for i in chosen]))
    report["local_pairs"] = encoder.pairs if encoder else 0
    report["truncated_pairs"] = encoder.truncated if encoder else 0
    if review is not None:
        report["draft_sha256"]=sha(review)
        report["draft_locations"]=locate_draft(json.loads(review.read_bytes()),pages,report["questions"])
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--card",required=True,type=Path)
    p.add_argument("--question",action="append",help="English, repeatable. Default: five general questions")
    p.add_argument("--model-dir",type=Path,help="Pinned CPU MiniLM files. Omit for lexical ranking only")
    p.add_argument("--full",action="store_true",help="Score every passage with pinned MiniLM")
    p.add_argument("--ranker",type=Path,help="Local JSON ranker, implies --full. Never authorizes training")
    p.add_argument("--combine",action="store_true",help="Fuse full MiniLM and BM25 rankings with RRF")
    p.add_argument("--diverse",action="store_true",help="Share display slots across questions without repeats when possible")
    p.add_argument("--review",type=Path,help="Locate a prior draft.json or mechanisms.json after retrieval")
    p.add_argument("--out",required=True,type=Path,help="New local JSON file with excerpts for review")
    args=p.parse_args()
    if args.out.exists():
        p.error("Use a fresh output file")
    try:
        result=search(args.card,args.question,args.model_dir,args.review,full=args.full,ranker=args.ranker,
                      combine=args.combine,diverse=args.diverse)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
            f.write("\n")
    except InputProblem as e:
        print(json.dumps(dict(status=e.status,issues=e.issues,remote_calls=0),ensure_ascii=False))
        return 2
    except (ImportError,OSError,ValueError) as e:
        p.error(str(e))
    print(json.dumps({k:v for k,v in result.items() if k not in ("questions","draft_locations")},ensure_ascii=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
