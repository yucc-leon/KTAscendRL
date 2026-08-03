import json, os
from collections import defaultdict

OPEN_SOURCE_PATTERNS = [
    'slimorca', 'wizardlm', 'sharegpt', 'wildchat', 'lmsys', 
    'alpaca', 'dolly', 'flan', 'cot', 'gsm8k', 'math', 'competition',
    'leetcode', 'conala', 'ds1000', 'mbpp', 'human_eval',
    'aya', 'coig', 'daring', 'helpsteer', 'tulu', 'ultrafeedback',
    'openassistant', 'evol', 'glaive',
    'crux', 'lingma', 'mceval', 'stackoverflow',
    'apigen', 'kwaiagent', 'code_act', 'function_calling',
    'swebench', 'needle', 'bookqa', 'arxiv_qa', 'longalign',
]

PROPRIETARY_PATTERNS = [
    'qwen_online', 'arena', 'hf_demo', 'redbook', 'online_docqa',
    'app_roleplay', 'app_5turn', 'online_logs',
    'labor_annotation', 'counterfactual', 'table_calculation', 'table_generation',
    'creative_writing_0408', 'multi_qapair',
]

DISTILLATION_PATTERNS = [
    'gpt4o', 'o1_mini', 'claude', 'opus', 'chatgpt', 'gpt-4',
]

base = '/sharedata/data/raw_corpus/Qwen3-repo/SFTData/data/sft/'

results = []

for root, dirs, files in os.walk(base):
    if 'deprecated' in root or '/tmp' in root:
        continue
    
    for f in files:
        if not f.endswith('.jsonl'):
            continue
        
        fp = os.path.join(root, f)
        rel_path = os.path.relpath(fp, base)
        
        f_lower = f.lower()
        data_type = 'unknown'
        
        if any(p in f_lower for p in DISTILLATION_PATTERNS):
            data_type = 'distillation'
        elif any(p in f_lower for p in PROPRIETARY_PATTERNS):
            data_type = 'proprietary'
        elif any(p in f_lower for p in OPEN_SOURCE_PATTERNS):
            data_type = 'opensource'
        else:
            dir_lower = root.lower()
            if 'qwen_online' in dir_lower:
                data_type = 'proprietary'
            elif 'labor_annotation' in dir_lower:
                data_type = 'proprietary'
            elif 'externel_data' in dir_lower:
                data_type = 'opensource'
            elif 'chatgpt-generated' in dir_lower:
                data_type = 'distillation'
            elif 'agents' in dir_lower:
                data_type = 'distillation'
            elif 'curation' in dir_lower:
                data_type = 'curation'
            elif 'fries' in dir_lower:
                data_type = 'curation'
        
        count = 0
        try:
            with open(fp, 'r', encoding='utf-8', errors='ignore') as fh:
                for line in fh:
                    if line.strip():
                        count += 1
        except:
            pass
        
        results.append((rel_path, data_type, count))

type_counts = defaultdict(int)
type_details = defaultdict(list)

for path, dtype, count in results:
    type_counts[dtype] += count
    type_details[dtype].append((path, count))

total = sum(type_counts.values())

print('=== Data Source Classification ===')
print()
for dtype in ['opensource', 'distillation', 'proprietary', 'curation', 'unknown']:
    if type_counts[dtype] > 0:
        cnt = type_counts[dtype]
        pct = cnt / total * 100
        print(f'{dtype:20s}: {cnt:>10,d} ({pct:>5.1f}%)')
        sorted_details = sorted(type_details[dtype], key=lambda x: x[1], reverse=True)[:5]
        for path, c in sorted_details:
            print(f'  - {path:70s} {c:>8,d}')

print()
print(f'Total: {total:,d}')
