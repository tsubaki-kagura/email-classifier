from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False  # 负号正常显示

# 默认数据路径和处理后 csv 数据路径
default_index_file_path = 'dataset/full/index'
default_csv_file_path = 'dataset/email_data.csv'


def load_data(data_path: str = default_index_file_path) -> pd.DataFrame:
    # 判断数据集 email_data.csv 是否存在, 存在则直接加载, 不存在则回退到逐封邮件解析, 然后再保存
    if (csv_file_path := Path(default_csv_file_path)).exists():
        return pd.read_csv(csv_file_path, encoding='utf-8')

    # 读取 index 文件
    index_file_path = Path(data_path)
    index_file = pd.read_csv(index_file_path, encoding='utf-8', sep=' ', names=('label', 'content'))

    # 分别将标签 spam 映射为 1、ham 标签映射为 0
    index_file['label'] = index_file['label'].map({ 'spam': 1, 'ham': 0 })

    # 定义邮件内容读取函数
    def read_content(email_file_path: str) -> str:
        email_file_path = (index_file_path.parent / email_file_path).resolve()
        data = email_file_path.read_bytes()

        # 语料以 GBK 中文邮件为主, 兼有少量 UTF-8, 按 UTF-8 -> GB18030 顺序解码
        for encoding in ('utf-8', 'gb18030'):
            try:
                text = data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            # 极少数邮件存在截断或混杂编码, 用替换字符兜底, 避免中断整体加载
            text = data.decode('gb18030', errors='replace')

        return ' '.join(filter(bool, map(str.strip, text.splitlines())))

    # 读取邮件文本内容
    index_file['content'] = index_file['content'].apply(read_content)

    # 保存解析后的数据
    index_file.to_csv(default_csv_file_path, encoding='utf-8', index=False)

    return index_file


# 标签分布分析
def tag_dist_analysis(labels: pd.Series):
    counts = labels.value_counts()
    counts.rename({ 1: 'spam', 0: 'ham' }).plot(kind='bar')
    plt.xlabel('label')
    plt.ylabel('count')
    plt.title('dist of label')
    plt.xticks(rotation=0)  # 标签水平显示
    plt.tight_layout()  # 自动调整布局, 防止标签文本重叠
    plt.show()


# 句子长度分析
def sentence_length_analysis(sentences: pd.Series):
    sentences_length = sentences.apply(len).sort_values()
    plt.figure(figsize=(10, 4))
    plt.hist(sentences_length, bins=30, edgecolor='black', color='steelblue')
    plt.xlabel('length')
    plt.ylabel('count')
    plt.title('dist of length')
    plt.tight_layout()  # 自动调整布局, 防止标签文本重叠
    plt.show()


def abnormal_length_analysis(data: pd.DataFrame):
    data['length'] = data['content'].apply(len)

    # 1. 依然计算异常阈值
    stats = data.groupby('label')['length'].quantile([0.25, 0.75]).unstack()
    stats.columns = ['q1', 'q3']
    stats['upper'] = stats['q3'] + 1.5 * (stats['q3'] - stats['q1'])
    data = data.join(stats, on='label')
    data['flag'] = np.where(data['length'] > data['upper'], '异常', '正常')

    # 2. 画图：箱线图不显示自带离群点
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(
        data=data, x='label', y='length', ax=ax,
        showfliers=False,  # 关键：隐藏自带的异常点
        color='lightblue'
    )

    # 3. 用 stripplot 画出所有点，并给异常点上色
    sns.stripplot(
        data=data, x='label', y='length',
        hue='flag', hue_order=['正常', '异常'],
        palette={ '正常': 'steelblue', '异常': 'red' },
        size=3, jitter=0.2, alpha=0.6, ax=ax
    )

    ax.set_yscale('log')
    ax.set_xlabel('标签')
    ax.set_ylabel('句子长度（log）')
    ax.set_title('各标签句子长度分布')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
