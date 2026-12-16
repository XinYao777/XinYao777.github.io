---
title: "Judge：从评价能力到优化有效性"
date: 2026-12-16T11:36:00+08:00
draft: false
tags: ["LLM-as-a-Judge", "Post-Training", "数据合成"]
categories: ["AI 技术思考"]
math: true
summary: "区分 Judge 的基础能力与使用机制，理解 Selection、Revision 及优化有效性。"
---

一个人机一致性很高的 Judge，是否一定适合用于优化答案？不一定。这里需要区分 Judge 本身的能力与利用 Judge 所产生的优化效果。

## 一、Judge 能做什么，以及 Judge 被用来做什么

Judge 能做什么，是能力问题；Judge 被用来做什么，是机制问题。

Judge 可以评价答案（Evaluation），也可以诊断问题并提供反馈（Critique）。这些信号既可以用于评测，也可以用于样本选择、答案修复和模型训练。

## 二、两类基础能力 × 两类优化机制

<figure style="margin: 1.5rem auto; text-align: center;">
  <img src="/images/judge-capabilities-framework.svg" alt="Judge 的两类基础能力与两类优化机制：Evaluation → Selection，Critique → Revision，最终指向 Human Quality Gain" style="width: 100%; max-width: 680px; height: auto; margin: 0 auto;" />
  <figcaption style="font-size: 0.85em;">概念结构示意：上层是 Judge 的信息能力，中层是利用这些信息的优化机制，下层才是真实质量收益。RL 等训练方法也可以利用评分或反馈信号，不限于图中两条路径。</figcaption>
</figure>

| Judge 的基础能力 | 输出信号 | 典型优化机制 |
| --- | --- | --- |
| Evaluation Capability（评价能力） | Score、Preference | Selection：Filter、Select、Best-of-K |
| Critique Capability（诊断与反馈能力） | Diagnosis、Feedback | Revision：Rewrite、Regenerate |

评价能力回答「什么答案更好」；反馈能力回答「答案哪里有问题，以及如何改进」。

能识别数学答案错误的 Judge，未必能定位错误步骤并提供正确的修复建议。两类能力需要分别衡量。表中的对应关系是典型用法，而非严格的一一映射。

## 三、Filter / Select 与 Critic 的本质区别

Filter 与 Select 本质上都是 Selection：前者剔除坏样本，后者选择好样本。

**Selection 在已有候选中寻找更好的答案；Critique + Revision 利用反馈产生新的候选答案。**

Selection：

$$
Y_1,\ldots,Y_K\sim p_\theta(y\mid x),\qquad Y^*=\arg\max_{Y_i}J(x,Y_i)
$$

其上限受已有候选集合的质量约束。

Critique + Revision：

$$
F=J_{\mathrm{critic}}(x,Y_0),\qquad Y_1\sim p_\theta(y\mid x,Y_0,F)
$$

反馈改变后续生成的条件分布，使生成器有机会产生原候选集中不存在的更优答案。

## 四、Optimization Effectiveness（优化有效性）

Judge 提供信号，Optimizer 利用信号。优化有效性衡量的不是 Judge 自身的判断准确性，而是这些信号通过优化机制带来的真实质量收益。

$$
\Delta H(J,A,B)=\mathbb E[H(X,Y_{\mathrm{after}})-H(X,Y_{\mathrm{before}})]
$$

其中，$J$ 为 Judge，$A$ 为优化机制，$B$ 为预算，$H$ 为独立的人类质量评价；生成器、任务分布与基线应明确指定。

因此，Evaluation Capability 可以通过人机一致性衡量，而 Selection Effectiveness 可以通过 Best-of-K 的真实质量增益衡量，Revision Effectiveness 则可以通过有反馈与无反馈的等预算修复实验衡量。

**Judge 不仅需要判断什么是好答案，还需要研究它提供的不同形式的信息，能否通过 Selection、Revision 和 Learning 三类机制，稳定地转化为真实质量提升。**

其中，Learning 是向模型参数优化的自然延伸，而非 Judge 的第三类基础能力。
