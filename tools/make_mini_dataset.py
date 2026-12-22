from pathlib import Path
import shutil, json
root=Path('.').resolve(); full=root/'dataset'/'echo_prompt'; mini=root/'dataset'/'echo_prompt_mini'
if mini.exists(): shutil.rmtree(mini)
for split in ('train','val'):
    imgs=sorted((full/'images'/split).glob('*.jpg'))
    pos=[p for p in imgs if (full/'labels'/split/(p.stem+'.txt')).read_text().strip()]
    neg=[p for p in imgs if not (full/'labels'/split/(p.stem+'.txt')).read_text().strip()]
    if split=='train':
        picked=pos[1::3]+neg[1::4]
    else:
        picked=pos[1::3]+neg[1::4]
    (mini/'images'/split).mkdir(parents=True); (mini/'labels'/split).mkdir(parents=True)
    for p in picked:
        shutil.copyfile(p, mini/'images'/split/p.name)
        shutil.copyfile(full/'labels'/split/(p.stem+'.txt'), mini/'labels'/split/(p.stem+'.txt'))
    print(split,'pos',sum(1 for p in picked if p in pos),'neg',sum(1 for p in picked if p in neg))
(mini/'data.yaml').write_text(f'path: {mini.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: echo_prompt\n',encoding='utf-8')

