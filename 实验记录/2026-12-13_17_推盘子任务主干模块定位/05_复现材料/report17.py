"""Render a self-contained diagnostic viewer using only verified rows."""
import base64
import json
import verify17 as v


def render(rows, pairs, effects):
    frame = base64.b64encode((v.raw/'frames/T2.png').read_bytes()).decode()
    data = {b:[[r['success'],r['steps']] for r in sorted(rows,key=lambda r:r['seed']) if r['bits']==b]
            for b in v.configs}
    values = dict(episodes=data, comparisons=pairs, terms=effects, seeds=v.seeds)
    template = (v.code/'template17.html').read_text(encoding='utf8')
    counts = v.load(v.raw/'results/design.json')['counts']
    fraction = (counts['projector']['elements'] + counts['action_queries']['elements'])/sum(r['elements'] for r in counts.values())
    template = template.replace('__SHARE__',f'{fraction:.2%}')
    return template.replace('__DATA__',json.dumps(values,ensure_ascii=False)).replace('__FRAME__',frame)


if __name__ == '__main__':
    v.main()
    rows = v.episodes()
    pairs,terms = v.crosscheck(rows,v.load(v.exp/'04_运行日志/review.json'))
    result = v.exp/'01_文字记录/实验17模块定位.html'
    result.write_text(render(rows,pairs,terms),encoding='utf8',newline='\n')
