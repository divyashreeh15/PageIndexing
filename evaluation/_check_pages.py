import json
ext = json.load(open('results/3M_2022_10K_tables.json', encoding='utf-8'))
for p in ext['pages']:
    if p['page_num'] in (24, 25, 27):
        print(f"=== PAGE {p['page_num']} ===")
        print(p['text'][:1200])
        print()
