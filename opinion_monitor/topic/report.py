from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
folder=Path(__file__).resolve().parent
PACKAGE=root.parent
def read(name):
    return pd.read_csv(folder/(name+'.csv'))
names=read('topic_name').set_index('topic_id').topic_name
t=read('topic_emotion_table').set_index('topic_id')
metrics=read('topic_coherence')
best=metrics.loc[metrics.coherence_c_v.idxmax()]
low=metrics.loc[metrics.perplexity.idxmin()]
check=read('duplicate_sensitivity')
assign=read('doc_topic_dist')
examples=read('topic_examples')
labels=['angry','fear','happy','neutral','sad','surprise']
zh=dict(zip(labels,['愤怒','恐惧','积极','无情绪','悲伤','惊奇']))
assert len(assign)==assign._id.nunique()==12000
assert len(names)==len(t)==int(best.k)
assert set(names.index)==set(t.index)
assert (t[labels].sum(axis=1)-1).abs().max()<.001
assert t.n_posts.sum()==(assign.topic_id>=0).sum()
assert len(list((root/'figures').glob('fig_wordcloud*.png')))==len(t)
lines=['# 微博话题与预测情绪','', '## 研究问题','疫情期间，不同微博话题的情绪构成有何差异？分析单位为样本中的微博记录，情绪取自 RoBERTa R05 分类器。','',
'## 比较与选型','先按清洗后的原帖正文归组。去除转发理由和短链接后匹配相同文本，短于8个字符的键改用完整分词文本。12000条记录得到9503组。每组取一条，固定划分7602组训练、1901组验证，两者没有相同分组键。该规则仍可能漏掉改写或近似转发。训练部分建词表，每种主题数使用三个随机种子（17、42、73）。','',
'|主题数|平均一致性 ± 标准差|平均验证困惑度 ± 标准差|','|---:|---:|---:|']
for r in metrics.itertuples():
    lines.append(f'|{r.k}|{r.coherence_c_v:.3f} ± {r.coherence_sd:.3f}|{r.perplexity:.0f} ± {r.perplexity_sd:.0f}|')
lines+=['',f'主要标准为前15个主题词的平均 c_v 一致性，窗口为110词。按此标准选出 K={int(best.k)}。困惑度最低的是 K={int(low.k)}。误差条表示随机初始化造成的标准差；实验未检验显著性。最终固定种子42，使用9503组代表文本拟合，将模型应用于全部记录。','',
'## 主题及其情绪构成','比例分母为分配到该主题的微博数。每条记录只取最大概率主题。无有效词的记录标记为 −1。','',
'|主题|微博数|样本占比¹|最常见预测情绪|该情绪占比|','|---|---:|---:|---|---:|']
for j,r in t.sort_values('n_posts',ascending=False).iterrows():
    lines.append(f'|{names[j]}|{r.n_posts}|{r.n_posts/t.n_posts.sum():.1%}|{zh[r.dominant_emotion]}|{r[r.dominant_emotion]:.1%}|')
lines+=['',f'¹ 分母为 {t.n_posts.sum()} 条可分配记录。','', '## 转发敏感性',
f'每组仅保留一条后，{sum(check.all_dominant==check.unique_dominant)}/{len(t)} 个主题的首位情绪保持一致。两种统计口径下，单个情绪占比的最大差异为 {check.max_change_pp.max():.1f} 个百分点。详见 duplicate_sensitivity.csv。','',
'## 如何解释结果','共现词反映用词习惯，同一组可能含多个事件。每个主题提供2条高概率和3条随机样本，供核查名称。模型输出含中性新闻报道、引语和转发者评论。分类结果描述本样本的文本表达，无法估计全体用户的心理状态。月度关键词来自统一模型各主题内的月度词频，小样本月份需谨慎解读。']
(root/'analysis_zh.md').write_text('\n'.join(lines)+'\n')
monthly=pd.read_csv(folder/'topic_month_share.csv')
posts=pd.read_csv(PACKAGE/'model_train/out/weibocov_pred.csv',dtype={'_id':str})
joined=posts.merge(pd.read_csv(folder/'doc_topic_dist.csv',dtype={'_id':str}),validate='one_to_one')
with (root/'analysis_zh.md').open('a') as out:
    out.write('\n## 汇报案例\n')
    for j in [5,1,6]:
        dominant=t.loc[j,'dominant_emotion']
        g=joined[(joined.topic_id==j)&(joined.pred_label==dominant)].copy()
        # Pick a concise example whose actual words match topic keywords.
        keywords=set(read('topic_keywords').query('topic_id==@j').head(15).keyword)
        short=g[g.content.str.len().between(20,150)].copy()
        short['hits']=short.tokens_filtered.apply(lambda s:len(set(str(s).split())&keywords))
        if short.empty:
            continue
        r=short.sort_values(['hits','prob'],ascending=False).iloc[0]
        excerpt=' '.join(r.content.split())[:115]
        peak=monthly[monthly.topic_id==j].nlargest(1,'share_in_month').iloc[0]
        out.write(f'\n**{names[j]}**。{int(t.loc[j,"n_posts"])}条中，{t.loc[j,dominant]:.1%}被预测为“{zh[dominant]}”。该话题在{peak.month}占当月有效样本的{peak.share_in_month:.1%}（{int(peak.n_posts)}条）。示例摘录：“{excerpt}”（记录 {r._id}）。此处按关键词重合度和主题概率选例，仅用于说明模型输出。\n')
