import json
import verify19 as v


def main():
    _,scores,tests,times = v.main()
    episodes = {m:[] for m in v.methods}
    for m in v.methods:
        for j in range(50):
            rows = v.load(v.results/f'{m}_{j:02}.json')['rows']
            episodes[m].append([[r['success'],r['steps']] for r in rows])
    payload = dict(scores=scores,times=times,tests=tests,episodes=episodes)
    html = (v.code/'template19.html').read_text(encoding='utf8')
    html = html.replace('__DATA__',json.dumps(payload,allow_nan=False))
    (v.exp/'01_文字记录/实验19混批闭环.html').write_text(html,encoding='utf8',newline='\n')


if __name__=='__main__':
    main()
