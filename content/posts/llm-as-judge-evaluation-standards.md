---
title: "评测的瓶颈不是判官，是标准：从 DoorDash 自然语言搜索看 LLM-as-a-Judge"
date: 2026-11-18T20:00:00+08:00
draft: false
tags: ["LLM-as-a-Judge", "评测", "搜索排序", "Rubric", "DoorDash"]
categories: ["AI 技术思考"]
math: false
summary: "从一个点击率评不了的 query 出发，一层层剥开 DoorDash 自然语言搜索的评测困境：人工标注慢且不一致、微调 reranker 只有 AUC 0.56，根因都不在模型，而在标准本身说没说清。顺着发现问题、解决问题的递进，评测标准的三层结构逐步浮现，最后收口成一套可迁移的方法论。"
---

> 本文由 DoorDash 工程博客 [LLM-as-a-Judge: Evaluating natural language search](https://careersatdoordash.com/blog/doordash-llm-as-a-judge-evaluating-natural-language-search/) 启发并复盘，结合「产品标准 / 执行规范 / 验收标准」的分层视角重新组织。原文及其引用的关键论文见文末「参考资料」。

传统外卖搜索做的是关键词匹配——「披萨」「寿司」或某家店名。用户清楚自己要什么时，这套够用。但相当一部分搜索，意图根本没法用 token 捕捉：「适合约会的温馨晚餐」（氛围）、「公司附近 15 块以内的快手午餐」（情境）、「给我个惊喜」（探索）、「无麸质、辣、便宜、还要快」（多重约束）。用户不是在报菜名，而是在表达一个需要「理解含义」而非「匹配字符」的意图。

DoorDash 的自然语言搜索（NLS）就是补这个缺口：一条 LLM 流水线，把模糊意图改写成结构化检索 query，语义向量召回，再按相关性排序。

系统建出来之后，真正的难题才浮现：「适合约会的温馨晚餐」返回的结果，你怎么 **evaluate** 对不对？这个 query 从没在日志里出现过，没有点击率可当 ground truth；而点击率、null rate 这些传统指标，既滞后又带噪声。人工标注看似是显而易见的答案——直到你真的动手去做。

本文从这个评不了的 query 出发，一层层往下剥。你会看到：每次以为找到了解法，它都会暴露出下一层更深的问题。而瓶颈自始至终不是「该让人、还是让 LLM judge 来判」，是**标准本身到底说清了没有**。

## 一、先用最直接的办法：人标，再训一个模型

评测速度直接卡着 NLS 的迭代速度——query rewrite、召回、排序每改一处，上线前都得有个质量信号。DoorDash 最初靠人工标注，但太慢：一轮 turnaround 要 2–5 天，而把承包商训练到能一致套用一套多约束 rubric，往往要数周的校准和指南返工。自然语言意图的相关性是**情境化**的，这天然推高 inter-annotator disagreement，标签因此不稳定。

要量化这件事有多伤，他们走了教科书打法：拿人标数据训一个 supervised relevance model。微调了一个基于 Qwen3 的 reranker，held-out set 上 AUC 只有 **0.56**——勉强比瞎猜好一点。

这个数字是整篇文章的第一个转折。因为换更强的模型、调更好的 loss，都救不了 0.56：你喂进去的监督信号本身是自相矛盾的。模型架构没问题，问题出在**标签**。于是真正该做的不是继续调模型，而是回头审计人标数据——**标签为什么这么吵？**

问题就这样被逼进了下一层：从「模型够不够好」，变成「我们到底拿什么在当对错的依据」。

## 二、把标签摊开：噪声集中在边界

既然问题在标签，就得先把标签摊开看。DoorDash 做了个平行评测——同一批 query–store pair，让人工标注员和一个 LLM judge（o3-mini）各打一遍。关键在于：这一步**故意只用最基础的评判标准、而非精心设计的 rubric**，就是要看人和模型两个「默认解读」到底差多远。

结果很刺眼。35 个人工复核的案例里，经过跨职能 adjudication，有 **19 个人标是错的**。放大到 6824 条 query–store 判断，misalignment 并非均匀分布：清晰相关的结果上分歧很低，但一到**边界 case**——mostly relevant、partially relevant、irrelevant——分歧率超过 **30%**。

这个分布才是要害，而且它不只属于搜索。**任何人工标签数据——人工评估结论、训练集标注——噪声往往都很大，而且集中在模糊地带，也就是分类边界。**而边界恰恰是模型学习信号最强的地方，偏偏噪声全堆在这里。于是 supervised 训练学到的不是稳定模式，而是一堆自相矛盾的信号——这正好解释了上一节那个 AUC 0.56。

再往里看，人标的错并不随机，而是几类**系统性**失败：

- **Modifier 等价盲区**：query「baked wings」，一家披萨店菜单上有 oven-roasted chicken wings（烤 = baked），人只给 0.5；LLM 抓到了等价关系，PM 裁定 1.0。
- **主观词没定义**：query「healthy vegan」，标注员默认「vegan = healthy」，把一家卖素汉堡配薯条的店判为完全相关；LLM 指出油炸并不符合「健康」。
- **阈值与菜单深度不一致**：query 里的「best」在 rubric 里是 4.7 分门槛，但人把一家 4.69 分的店判成 1.0；query「vanilla coffee」店里只有「vanilla milk」，人没翻到底就判了相关。

把这些错归一下，它们来自两个不同的来源。原文特意把这两者并列，而这正是最该保留的区分——塌成一句「rubric 没说清」就看不出后面的方案为什么要分两条腿走。

**一是 random error（随机误差）**。规模化之下，标注员会偶尔漏掉菜单深度或某个同义词，像上面「vanilla coffee 没翻到底」那样。它不成系统，表现为 variance：同一个人、同一条 query，这次标对、下次可能标错。

**二是 rubric–intent mismatch（标准与意图的错配）**。这才是更大的那一个：对「healthy」「fast」这类主观修饰词，每个标注员套的是各自隐式的启发式；对时间、价格、评分的严格程度也因人而异。自然语言 query 很少是单一菜名，而是编码了多个约束和修饰语义——相关性本质上是跨多个 **facet** 的**联合满足**问题。rubric 不把这些 facet 显式拆出来，标注员就被逼着即兴发挥，于是分歧是系统性的 bias，而非偶发的 noise。

为什么非得把这两者分开？因为解法不是一回事。random error 只能靠削自由度来压——二元化、聚合、让每条判断少留可解读的空间；rubric–intent mismatch 则要靠把标准本身说清来治——把「什么算对」拆成一组 facet。后面 DoorDash 的方案正是同时打这两处：用二元问句压 variance，用 facet 拆解治 bias。

> **一个 takeaway**：评估一件事物的好坏，从来不是「找个人来标」就能解决的——真正决定上限的，是「好坏的标准与定义」说清了没有。瓶颈自始至终不是「该让人、还是让 LLM judge 来判」，而是**标准本身到底说清了没有**。

到这里，第一层标准浮现了——**产品（标注）标准**，也就是「什么算对」的定义。它的要点不在写得多细，而在把相关性拆成一组好的 facet：

- **User-grounded**：facet 对应用户体验的真实维度（「核心匹配」vs「修饰 / 约束满足」），不是系统内部实现细节。
- **互不重叠**：每个 facet 只测一种能力，失败才可归因；重叠会重复计数、模糊诊断。
- **Evidence-based**：每条检查都能从 query + 可观测的店铺 / 菜单信号答出来，而不是靠推测偏好或「氛围」。
- **粒度适中**：既不要脆弱的硬编码例外清单，也不要泛泛的「这算不算好匹配」。

但产品标准只回答了「什么算对」。facet 列出来之后，**每个 facet 具体怎么判、才能让人和 LLM 都收敛到同一答案**——这是下一层要剥的问题。

## 三、多档打分是伪精度：改成能填表的二元问句

产品标准回答了「什么算对」，却没回答「怎么判」。而第二层的坑，恰恰藏在打分形式里。

一个多档相关性量表（0 / 0.5 / 0.8 / 1.0）看着很细腻，可中间那几档根本不可复现：「partially」和「mostly」的界线很少锚定到客观证据，稍有解读差异分数就漂移，却说不清谁错。这种不稳定对人和 LLM judge 一视同仁——伪精度骗的是所有 evaluator。

DoorDash 的解法是砍掉自由度：把一次模糊的总打分，重构成**一组离散的二元检查**，每个检查只对一个 facet 问 Yes/No，最后再聚合成总判。rubric 的重设计长这样：

> **Before**：给这家店对 query「healthy cheap tacos」的相关性打 0–1 分。
>
> **After**（三个 Yes/No）：
> - 这家店卖 tacos 或近似等价物吗？
> - 有 $12 以下的选项吗？
> - 有健康倾向的选项——沙拉、烤制、低卡吗？

模糊 query 也一样拆。「cozy date night dinner」→ cuisine 适合约会吗？有正餐（不只咖啡 / 小吃）吗？均分 > 4.5 吗？每个二元问题几乎不留解读空间。切到这种 decomposed rubric 后，LLM judge 与人标之间的 variance 明显下降——拆解本身就消掉了大部分分歧。

facet 独立还顺带带来一个好处：每条检查自洽、互不依赖，于是不必串行、可以并行跑，也就避开了把所有约束塞进一个 prompt 时的相互干扰。chain-of-thought 则补在每条检查内部，先推证据再答 Yes/No，提升单次判断的可靠性。两者别混为一谈——原文落在「sequentially」一词上，容易让人以为必须顺序，其实关键是独立，不是顺序。

到这里，第二层标准浮现了——**执行规范（标注规范）**，也就是「怎么判」：二元化、证据锚定、facet 独立判别（可并行、互不干扰）、每条检查内部走 chain-of-thought、整份 rubric 做到 form-fillable（照着填就行，不靠感觉）。

> **一个 takeaway**：多档评分的「细腻」往往是伪精度；把一个复杂判断拆成一串 form-fillable 的二元子决策，是降低任意评判者（无论人还是模型）variance 的通用手段——这和 G-Eval「让 judge 按结构化步骤走、而非直接吐一个分」的发现是同一回事。

但执行规范只保证了「判得稳」。判得稳不等于判得对——如果拿来对齐的那个「标准答案」本身就是噪声呢？这就逼出下一层。

## 四、先解决「拿什么当真值」

judge 判得稳，只说明它自洽，不说明它判得对。要回答「对不对」，得先有个能信的参照，而单个标注员恰恰不是——上一节已经看到他们在边界上彼此矛盾。DoorDash 把参照换成**仲裁共识**（adjudicated consensus）：同一批 golden set 先由人按二元 facet 逐条标注，分歧经跨职能裁定收敛。要紧的是，这份共识是**落在每个 facet 上的**，不是只给一个总分——上一节既然把相关性拆成了独立 facet，真值就必须按 facet 建，总判再由各 facet 聚合，否则 per-facet 的指标根本无从算起。judge 对齐的，就是这份 per-facet 共识，而不是任何单个 rater 的原始标签。

校准（calibration）就围着这份共识转：judge 跑一遍 golden set，比对齐程度，哪里偏了就回去调 prompt、补上下文（菜单元数据、店铺属性）或改 rubric。这里的因果很容易搞反——judge 持续在某个模式上和人分歧时，该先怀疑 rubric，而不是默认 judge 错。很多「judge 判错」追到底，是 rubric 没把那条 facet 说清，judge 只是忠实暴露了标准的漏洞。

对齐之后，验收才从「periodic 的主观标注」变成「持续的量化信号」，两条轨道同时跑：线上 trace 每天过一遍 judge，用 per-facet 的 NDCG@5、precision 填进质量看板；工程师一开 PR 碰到搜索链路，改动就被部署到 sandbox、重放标准 query 集、control 与 treatment 并排判，judge 直接给出对比理由和 pass/fail，回归在上线前就被挡下。

让这套能长期成立的最后一块，是 **rubric 版本化**，而它本身就是一摊系统工程。标准不是一次写定的文档：每次新增 facet、调阈值、改权重，都要走变更评审、bump 一个版本号、再对 golden set 重新 re-baseline 校准；每条历史数据点都打上它当时的 rubric 版本，跨时间的指标才可比，否则你分不清指标的变化到底是模型动了、还是尺子动了。换句话说，rubric 迭代得当成一项**持续的运维工作**来排期和治理，而不是上线前的一次性配置——这恰是 DoorDash 复盘时承认当初低估、建议下次尽早把评审、版本、re-baseline 流程建起来的地方。

到这里第三层浮现——**验收标准**，回答「怎么算过」：以仲裁共识为真值，以 per-facet 量化指标为闸门，用 PR 卡口挡回归，靠 rubric 版本化保证可比。

> **一个 takeaway**：任何评测体系都得先解决「拿什么当真值」。单个标注者、单次人评都不配当 ground truth，可信的参照是收敛后的共识；而验收标准的本质，就是把这份共识固化成能自动跑、能复算、能追版本的量化闸门。

但三层标准都立起来，真跑起来照样会炸——而且三次翻车各是一类不同的错，每一类都逼着 DoorDash 回头改 rubric、改 judge，甚至改产品本身。

## 五、三次翻车：聚合掩盖、维度缺失、judge 盲点

### 聚合指标会掩盖失败，per-facet 才看得见真问题

最初的评测对每个 query 只算一个总的 NDCG（normalized discounted cumulative gain）。对多 facet 的 query，这等于把所有 facet 上的表现搅成一个数。query「gluten free fast spicy affordable」就栽在这里：返回的店里，有些完美满足了饮食和价格，却在「快」上集体失败。因为所有打了 dietary 标签的 query 的 NDCG 被聚在一起，速度上的失败把饮食分数一起拖了下来。

于是出现了最误导人的一幕：**团队在排查一个根本不存在的饮食问题**。dietary 的分数看着低，可真实原因在 speed。解法只能是把每个 facet 独立评——per-facet NDCG 一拆，表现的全貌立刻出来：cuisine 和 price 很强，speed 和 location 是坏的。

更关键的是，per-facet 不只诊断，还直接浮出工程优先级。location 之所以差，是流水线缺实时地理定位——一个从弗吉尼亚 Richmond 发出的「McDonald's on Market Street」，系统用的是消费者的家庭地址，而不是把 query 里的街道解析到当前坐标。speed 差，是因为没接实时 ETA。这两个缺口在聚合分数里**完全看不见**，拆开才现形。

### 模糊 query 暴露的不是 judge 不行，是 rubric 缺了维度

结构化 query（「spicy cheap tacos」）有相对清晰的相关性标准；模糊 query（「cozy date night dinner」「something new and exciting」）逼着 rubric 去处理它从没预料过的维度。数据上，discovery / 犹豫型 query 在所有类型里得分最低：NDCG@5 = **0.743**，而 vibe/mood 型有 **0.844**。

往下挖，原因出乎意料：对同一个消费者的不同 query，平均有 **40%** 的店铺结果是重复的。query rewrite 把多样的意图塌缩成了相似的检索 query，而 rubric 根本没有惩罚这件事的机制——它只会看「菜系匹不匹配画像」，于是把一个毫无新意的结果判成相关。初始的 rubric 默认了「相关 = 匹配」，但对探索型意图，匹配得太准恰恰是失败。

这逼出 rubric 原先缺的两个维度：

- **Novelty / familiarity（新鲜度）**：对「surprise me with something new」，返回消费者常下单的店是失败。DoorDash 引入动态加权——探索型 query 上，匹配画像的店权重 **-1**；复购型 query 上，权重 **+1**。同一个「匹配画像」的信号，在不同意图下符号相反。
- **Price / rating alignment（价格与评分对齐）**：模糊 query 不写价格也不写质量，但消费者有隐含期待。于是把历史价格区间和店铺评分下限（≥ 4.5）也纳进 facet，即便 query 压根没提。

注意这里的因果方向：judge 没判错，是 rubric 的维度表不全。这正好印证了第二节的那条——judge 持续和人分歧时，先查 rubric，别默认 judge 错。

### 校准是双向的：judge 也会暴露自己的盲点

但也不能走到另一个极端、以为 judge 永远对。校准每跑一轮，judge 自己的推理缺口同样会浮出来：

- **价格阈值**：「tacos under $20」，judge 判的是店铺级相关性，没按单品价过滤——一家有一款 $12 taco、二十款 $25 主菜的店被判为相关。
- **菜单定制**：「spicy ramen」，judge 不知道辣度在很多店是可定制项，基础菜品写的是「ramen」而非「spicy ramen」，于是漏判。
- **展示逻辑错配**：「top rated」类 query，judge 把评分 4.69 的店判为不合格（rubric 门槛 4.7），可 app UI 会四舍五入显示成 4.7。评测没对齐用户实际看到的东西。

每一项的修法都一样：给 judge 补上它缺的那块上下文——单品级定价、定制标记、按展示规则四舍五入后的评分。于是一个闭环反复出现：**产品改动 → 评测缺口 → rubric 更新 → judge 重新校准 → 下一次产品改动。**

> **一个 takeaway**：三次翻车是三类不同的错——聚合掩盖（指标粒度错）、维度缺失（rubric 不全）、judge 盲点（上下文不足）。它们的共同点是：失败从来不在「judge 这个模型够不够强」，而在包着 judge 的那套测量系统有没有把粒度、维度、上下文给对。校准是双向的，rubric 和 judge 互相暴露对方的漏洞。

## 六、如果你要照着做：几条换来的经验

把上面的东西收成可操作的建议。先说两条 DoorDash 复盘时承认「如果重来会做得不一样」的——它们最容易被忽略，因为一开始看着像是「做得更细」，其实是反的。

- **从最简 facet 集开始，别用冗长的例外清单**。最初的 rubric 编码了太多特例，维护成本涨上去、准确率却没动。rubric 文本一旦变成「如果 A 则 B，除非 C」，人和 LLM judge 都会变脆——例外越多，收敛越差。先用能捕捉用户体验的最小 facet 集，等数据逼你加特例时再加。
- **评测质量的天花板是上下文质量**。很多「judge 判错」追到底是信号缺失：单品级定价、菜单定制标记、和原始元数据不同的展示逻辑（第五节那三个盲点都是）。所以与其先调 prompt，不如先把已知难维度（location、speed 这类）的上下文补全——judge 再聪明也判不了它看不见的东西。

其余几条前面已经展开，这里只收口：二元相关性优先于多档量表（压 variance，且与 AUC 对齐）；人工标签尽早用一个 LLM judge 平行审计，别等训完模型才发现监督信号是噪声；从第一天就按 facet 评、别让聚合指标骗你；把 rubric 当**产品工件**来版本化、排期、re-baseline，而不是上线前的一次性配置。

> **一个 takeaway**：这些建议指向同一件事——评测体系的脆弱，几乎都来自「想一次把标准写全」。最简 facet + 充足上下文 + 持续迭代，比一份试图穷举例外的庞大 rubric 更能扛住真实世界。

## 七、这项工作真正改变了我对「评测」的认识

动笔前，我会把评测想成一个**名词**：一套标准、一批标好的数据、一次验收。读完后它更像一个**动词**——一个需要被持续校准的测量仪器。你维护的不是一份 golden set，而是「产品改动 → 评测缺口 → rubric 更新 → judge 重新校准」这个闭环。rubric 要版本化、要 re-baseline，正是因为尺子会随产品一起漂；量出来的数得标注「这是用哪把尺子量的」，跨时间才可比。

第二个反直觉的点：把判断交给 LLM，可靠性的来源不是模型更聪明，而是你**替它削掉了自由度**。二元 facet、证据锚定、form-fillable 的 rubric，做的都是同一件事——让任何合格的评判者，无论人还是模型，都收敛到同一答案。judge 只是这把尺子的执行器，不是尺子本身。

这套方法论——**decompose（拆成独立 facet）→ calibrate（对齐仲裁共识）→ automate（日常监控 + PR 卡口）**——能迁移到任何「人工标签昂贵、意图是组合式」的评测任务，远不止搜索：推荐、文档问答、Agent 轨迹评分，凡是「什么算对」本身就难定义的地方，瓶颈都会落在标准、而不是判官上。

业界的下一步也朝这个方向走。阿里的 TaoSR1 [4] 和 LORE [5] 把相关性从「匹配」重构成带 chain-of-thought 的多步推理（LORE 报告三年多累计在线质量 **+27%**），印证了「逐 facet 推理的 judge 优于整体打分」；Amazon 的 PRECISE [11]、LinkedIn 的 SAGE [8] 用约 100 条人标撬动数千条 LLM 判断，把有原则的人–LLM 结合做成常态（SAGE 把成本降到约 **1/92**）；RocketEval [9]、GEPA [10] 则在自动化 rubric / prompt 演进上推进。一个该记住的告警来自 Google DeepMind [7]：LLM judge 对 LLM 生成的排序有系统性偏好（bias）——尺子本身也会偏心，这又是一处需要持续监控的校准风险。

## 参考资料

- 原文：Xiaochang Miao, Heather Song. [LLM-as-a-Judge: Evaluating natural language search](https://careersatdoordash.com/blog/doordash-llm-as-a-judge-evaluating-natural-language-search/). DoorDash Engineering Blog, 2026-05-14.
- [1] Liu, Y. et al. "G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment." arXiv:2303.16634, 2023.
- [4] Dong, C. et al. "TaoSR1: The Thinking Model for E-commerce Relevance Search." Alibaba. arXiv:2508.12365, 2025.
- [5] Lu, C. et al. "LORE: A Large Generative Model for Search Relevance." Alibaba. arXiv:2512.03025, 2025.
- [7] Balog, K., Metzler, D., Qin, Z. "Rankers, Judges, and Assistants: Towards Understanding the Interplay of LLMs in Information Retrieval Evaluation." Google DeepMind. arXiv:2503.19092, 2025.
- [8] Le, B. et al. "SAGE: Scalable AI Governance & Evaluation." LinkedIn. arXiv:2602.07840, 2026.
- [9] Wei, T. et al. "RocketEval: Efficient Automated LLM Evaluation via Grading Checklist." ICLR 2025. arXiv:2503.05142.
- [10] Agrawal, L. et al. "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning." ICLR 2026 Oral. arXiv:2507.19457.
- [11] "PRECISE: Reducing the Bias of LLM Evaluations Using Prediction-Powered Ranking Estimation." Amazon. AAAI 2026. arXiv:2601.18777.
