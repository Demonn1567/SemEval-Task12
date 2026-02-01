#!/usr/bin/env python3
"""
SemEval 2026 Task 12: Abductive Event Reasoning (AER)
Using Groq FREE tier (30 req/min - much better than Gemini!)

Usage:
    python quick_start_groq.py --api-key YOUR_GROQ_KEY --split test
"""

import os
import sys
import json
import argparse
import time
import re
from typing import List, Dict, Any
from dataclasses import dataclass

try:
    from tqdm import tqdm
except ImportError:
    os.system("pip install tqdm")
    from tqdm import tqdm

try:
    from groq import Groq
except ImportError:
    print("Installing groq...")
    os.system("pip install groq")
    from groq import Groq


# ============================================================================
# DATA HANDLING
# ============================================================================

def load_jsonl(filepath: str) -> List[Dict]:
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def load_json(filepath: str) -> Any:
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_jsonl(data: List[Dict], filepath: str):
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

@dataclass
class AERDataset:
    questions: List[Dict]
    docs: Dict[int, Dict]
    
    @classmethod
    def from_directory(cls, data_dir: str) -> 'AERDataset':
        questions = load_jsonl(os.path.join(data_dir, 'questions.jsonl'))
        docs_raw = load_json(os.path.join(data_dir, 'docs.json'))
        docs = {item['topic_id']: item for item in docs_raw} if isinstance(docs_raw, list) else docs_raw
        return cls(questions=questions, docs=docs)
    
    def __len__(self):
        return len(self.questions)
    
    def get_instance(self, idx: int) -> Dict:
        q = self.questions[idx]
        topic_docs = self.docs.get(q['topic_id'], {'docs': []})
        return {'question': q, 'docs': topic_docs.get('docs', []), 'topic': topic_docs.get('topic', '')}


# ============================================================================
# PROMPTS
# ============================================================================

def build_context(docs: List[Dict], max_docs: int = 6, max_words: int = 350) -> str:
    parts = []
    for i, doc in enumerate(docs[:max_docs]):
        title = doc.get('title', f'Document {i+1}')[:60]
        content = doc.get('content', doc.get('snippet', ''))
        words = content.split()
        if len(words) > max_words:
            content = ' '.join(words[:max_words]) + '...'
        parts.append(f"[Doc {i+1}: {title}]\n{content}")
    return "\n\n".join(parts)

def build_prompt(instance: Dict, max_docs: int = 6, max_words: int = 350) -> str:
    q = instance['question']
    docs = instance['docs']
    
    prompt = """You are an expert in causal reasoning. Identify the most plausible direct cause(s) of the given event.

Rules:
1. Cause must happen BEFORE the event
2. Focus on DIRECT causation
3. One or more options may be correct
4. Reply with ONLY the letter(s): "A" or "A,B" etc.

"""
    if docs:
        prompt += f"=== Context ===\n{build_context(docs, max_docs, max_words)}\n\n"
    
    prompt += f"""=== Event ===
{q['target_event']}

=== Options ===
A. {q['option_A']}
B. {q['option_B']}
C. {q['option_C']}
D. {q['option_D']}

Answer (letter(s) only):"""
    return prompt


# ============================================================================
# EVALUATION
# ============================================================================

def parse_prediction(text: str) -> set:
    text = text.strip().upper()
    valid = {'A', 'B', 'C', 'D'}
    
    # Clean up common patterns
    text = re.sub(r'^(THE ANSWER IS|ANSWER:|MY ANSWER IS|I THINK IT\'S|IT\'S)\s*', '', text, flags=re.IGNORECASE)
    text = text.strip()
    
    # Handle comma-separated
    if ',' in text:
        found = set()
        for p in text.split(','):
            for opt in valid:
                if opt in p.strip().upper():
                    found.add(opt)
        if found:
            return found
    
    # Handle "and" separated like "A and B"
    if ' AND ' in text.upper():
        found = set()
        for p in text.upper().split(' AND '):
            for opt in valid:
                if opt in p.strip():
                    found.add(opt)
        if found:
            return found
    
    # Look for standalone letters
    found = set()
    for opt in valid:
        if re.search(rf'\b{opt}\b', text):
            found.add(opt)
    
    if not found:
        for char in text:
            if char.upper() in valid:
                return {char.upper()}
    
    return found if found else {'A'}

def calculate_score(pred: set, gold: set) -> float:
    if not pred:
        return 0.0
    if pred == gold:
        return 1.0
    if pred.issubset(gold):
        return 0.5
    return 0.0

def evaluate(predictions: List[str], gold_answers: List[str]) -> Dict:
    scores = []
    for pred, gold in zip(predictions, gold_answers):
        p = parse_prediction(pred)
        g = set(a.strip().upper() for a in gold.split(','))
        scores.append(calculate_score(p, g))
    return {
        'average_score': sum(scores) / len(scores),
        'full_match': sum(1 for s in scores if s == 1.0),
        'partial_match': sum(1 for s in scores if s == 0.5),
        'incorrect': sum(1 for s in scores if s == 0.0),
        'total': len(scores)
    }


# ============================================================================
# GROQ MODEL
# ============================================================================

class GroqModel:
    """
    Groq FREE tier limits (as of 2024):
    - llama-3.1-8b-instant: 30 req/min, 14,400 req/day
    - llama-3.3-70b-versatile: 30 req/min, 14,400 req/day  
    - mixtral-8x7b-32768: 30 req/min, 14,400 req/day
    """
    
    MODELS = {
        'llama-8b': 'llama-3.1-8b-instant',
        'llama-70b': 'llama-3.3-70b-versatile',
        'mixtral': 'mixtral-8x7b-32768',
    }
    
    def __init__(self, api_key: str, model_key: str = 'llama-70b'):
        self.client = Groq(api_key=api_key)
        self.model_name = self.MODELS.get(model_key, model_key)
        self.request_times = []
        print(f"✓ Initialized Groq: {self.model_name}")
    
    def _rate_limit(self):
        """Ensure we don't exceed 30 requests per minute."""
        now = time.time()
        minute_ago = now - 60
        
        # Remove old timestamps
        self.request_times = [t for t in self.request_times if t > minute_ago]
        
        # If at limit, wait
        if len(self.request_times) >= 28:  # Stay under 30
            sleep_time = 60 - (now - self.request_times[0]) + 1
            if sleep_time > 0:
                print(f"\n⏳ Rate limit approaching, waiting {sleep_time:.0f}s...")
                time.sleep(sleep_time)
                self.request_times = []
    
    def predict(self, prompt: str, max_retries: int = 5) -> str:
        for attempt in range(max_retries):
            try:
                self._rate_limit()
                
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are an expert in causal reasoning. Answer with only the letter(s) of correct option(s)."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,
                    max_tokens=30
                )
                
                self.request_times.append(time.time())
                return response.choices[0].message.content.strip()
                
            except Exception as e:
                error_str = str(e).lower()
                
                if "rate" in error_str or "limit" in error_str or "429" in error_str:
                    wait = 30 * (attempt + 1)
                    print(f"\n⚠️ Rate limited. Waiting {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"\n⚠️ Error: {e}")
                    if attempt < max_retries - 1:
                        time.sleep(5)
        
        return "A"


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_inference(model: GroqModel, dataset: AERDataset, 
                  output_file: str, max_docs: int = 6) -> List[Dict]:
    """Run inference with progress saving."""
    
    # Check for existing progress
    progress_file = output_file + '.progress'
    processed_ids = set()
    results = []
    
    if os.path.exists(progress_file):
        with open(progress_file, 'r') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    processed_ids.add(item['id'])
                    results.append(item)
        print(f"\n📂 Resuming: {len(processed_ids)} already done")
    
    remaining = len(dataset) - len(processed_ids)
    est_time = remaining * 2.5 / 60  # ~2.5s per request with rate limiting
    
    print(f"\n🚀 Processing {remaining} instances")
    print(f"   Estimated time: ~{est_time:.0f} minutes")
    print(f"   (Progress auto-saved - safe to stop/resume)\n")
    
    with open(progress_file, 'a') as pf:
        for i in tqdm(range(len(dataset)), desc="Processing"):
            instance = dataset.get_instance(i)
            q = instance['question']
            qid = q.get('id', f'q-{i}')
            
            if qid in processed_ids:
                continue
            
            prompt = build_prompt(instance, max_docs=max_docs)
            raw = model.predict(prompt)
            parsed = parse_prediction(raw)
            
            result = {
                'id': qid,
                'topic_id': q.get('topic_id'),
                'prediction': ','.join(sorted(parsed)),
                'raw_prediction': raw,
                'golden_answer': q.get('golden_answer')
            }
            
            results.append(result)
            pf.write(json.dumps(result, ensure_ascii=False) + '\n')
            pf.flush()
            
            if (len(results)) % 50 == 0:
                print(f"\n   ✓ {len(results)}/{len(dataset)} complete")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='SemEval 2026 Task 12 with Groq')
    parser.add_argument('--api-key', required=True, help='Groq API key')
    parser.add_argument('--model', default='llama-70b',
                        choices=['llama-8b', 'llama-70b', 'mixtral'],
                        help='Model to use (default: llama-70b)')
    parser.add_argument('--data-dir', default='./semeval2026-task12-dataset')
    parser.add_argument('--split', default='test', choices=['train', 'dev', 'test'])
    parser.add_argument('--output', default='predictions.jsonl')
    parser.add_argument('--max-docs', type=int, default=6)
    args = parser.parse_args()
    
    print("=" * 60)
    print("SemEval 2026 Task 12: Abductive Event Reasoning")
    print("Using Groq FREE Tier (Llama 3.3 70B)")
    print("=" * 60)
    
    # Load data
    data_path = os.path.join(args.data_dir, f'{args.split}_data')
    print(f"\n📂 Loading {data_path}...")
    dataset = AERDataset.from_directory(data_path)
    print(f"   Found {len(dataset)} instances")
    
    # Initialize model
    model = GroqModel(args.api_key, args.model)
    
    # Run
    results = run_inference(model, dataset, args.output, args.max_docs)
    
    # Evaluate if possible
    if results and results[0].get('golden_answer'):
        preds = [r['prediction'] for r in results]
        golds = [r['golden_answer'] for r in results]
        metrics = evaluate(preds, golds)
        print(f"\n{'=' * 60}")
        print("📊 RESULTS")
        print(f"{'=' * 60}")
        print(f"   Score: {metrics['average_score']:.4f}")
        print(f"   Full Match: {metrics['full_match']}/{metrics['total']}")
        print(f"   Partial: {metrics['partial_match']}/{metrics['total']}")
    
    # Save final submission
    submission = [{'id': r['id'], 'prediction': r['prediction']} for r in results]
    save_jsonl(submission, args.output)
    
    print(f"\n{'=' * 60}")
    print("✅ DONE!")
    print(f"{'=' * 60}")
    print(f"   Output: {args.output}")
    print(f"   Count: {len(submission)}")
    
    # Cleanup
    progress_file = args.output + '.progress'
    if os.path.exists(progress_file):
        os.rename(progress_file, args.output + '.backup')


if __name__ == '__main__':
    main()