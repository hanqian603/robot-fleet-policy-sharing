import base64
import json
import verify18 as v


def render(rows,bench,episodes):
    images = [base64.b64encode((v.raw/f'frames/{t}.png').read_bytes()).decode() for t in v.tasks]
    data = {m:{t:[] for t in v.tasks} for m in v.methods}
    for r in sorted(episodes,key=lambda x:x['seed']):
        data[r['method']][r['task']].append([r['success'],r['steps']])
    payload = dict(rows=rows,bench=bench,episodes=data,images=images)
    template = (v.code/'template18.html').read_text(encoding='utf8')
    return template.replace('__DATA__',json.dumps(payload,allow_nan=False))


if __name__=='__main__':
    rows,_,bench = v.main()
    html = render(rows,bench,v.episodes())
    (v.exp/'01_文字记录/实验18分层合并.html').write_text(html,encoding='utf8',newline='\n')
