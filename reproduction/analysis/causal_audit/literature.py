"""Evidence-annotated method audit. Indexed full texts stay local and ignored."""
import collections
import re
from reproduction.analysis.causal_audit.common import OUT,read,save,export,sha

# These are human-reviewed summaries, not conclusions inferred from paper titles.
# Formula strings are schematic summaries; equation numbers/evidence are supplied
# separately, and original symbol conventions take precedence.
REVIEWS = {
'QETT5I7S': ('已实现但与原论文有差异','SVTRv2 Tiny/Small/Base；训练SGM+FRM/CTC，推理移除SGM',
 'CTC+语义引导监督；MSR四比例桶','L=0.1 L_CTC+L_SGM（本项目调用官方实现）',
 'FRM重排视觉序列；CTC潜路径，非强制HR/LR逐帧一致','CTC标准blank；无本文式blank校准','MSR动态T；标签mask',
 '原论文预训练语料与TextZoom微调不同','官方模型已在仓库；本项目30轮适配不等于完整预训练复现','低：组件已有','主公共基线；不能把补回MSR计为新贡献','方法3.1–3.4；官方组件源码','ICCV2025','https://github.com/Topdu/OpenOCR'),
'3VZB8QQS': ('不适合当前任务','CNN+双向LSTM+CTC','序列识别基线，不是KD','L=-log sum_{B(pi)=y} P(pi|x)',
 'CTC路径求和','标准blank','可变字符串/时间步','原工作使用合成STR','需另建CRNN对照，非本轮必要','中','背景解释CTC；不能当新蒸馏方法','网络与转录层章节；实验3.2','TPAMI2017',''),
'CI2GEYQC': ('不适合当前任务','SVTR视觉模型+CTC','单视觉识别，不是KD','L_CTC',
 'CTC；局部/全局混合','标准blank','论文自己的输入/长度设置','MJ/ST等原训练语料','换架构会引入混杂','中','背景；不替代SVTRv2官方对齐','模型章节与实验3.2','IJCAI2022',''),
'B3SBVRDB': ('不适合当前任务','ViT+置换自回归语言解码器','置换语言建模与cloze迭代','E_permutation sum_t -log p(y_t|context,x)',
 '字符位置query/置换注意力mask','无CTC blank','BOS/EOS/pad与最大字符长度','原STR训练集','不同解码器，需要新模型','高','可作未来异构验证，不能说CTC逐帧KL复现了PARSeq','方法3及附录训练mask','ECCV2022','https://github.com/baudm/parseq'),
'Q42IGEQG': ('不适合当前任务','图像Transformer+文本Transformer','预训练OCR序列生成','sum_t -log p(token_t|prefix,image)',
 'wordpiece自回归','无CTC blank','EOS/token长度','大量图像/文本预训练','改变部署结构与任务协议','高','背景；不纳入当前Tiny损失归因','TrOCR Model Architecture及预训练章节','AAAI2023','https://aka.ms/trocr'),
'EWNUA58U': ('尚未实现','ViT+PLD；先训教师，再以cloze输出蒸馏同规模学生',
 '伪标签NLL+全上下文教师到部分上下文学生的软知识','NLL(pseudo)+lambda KL(p_T(.|all-other-chars,x)||p_S(.|partial-context,x))',
 '字符位置及语言上下文mask；非CTC时间帧','无CTC blank','字符/EOS上下文长度','原文Real/RBU及伪标签；并非必须新增外部样本','完整教师训练+离线cloze预测+学生训练','高','可借鉴但不能直接套CTC；现有MC采样KD和R-Drop都非CSD','4.2 Eq9–10','CVPR2025',''),
'HFYRU8Q5': ('尚未实现','检测/分割教师学生；训练期Can特征损失支路',
 '学生query、教师key/value的非局部变换后特征匹配','F*=F_S+W_z[(theta(F_S)^T phi(F_T)) g(F_T)/C]; Lfeat=||IN(F*)-IN(F_T)||²',
 '非局部one-to-all空间关系；原文非softmax点积；教师K/V池化','不建模CTC blank','可不同空间token数；需通道投影/位置策略','原文COCO/Cityscapes等；可改用现有配对图','教师前向+训练期投影与空间相关矩阵','中高','E5-FD单层余弦不等于CanKD；若移植须支路独立且推理无教师','3.1–3.3 Eq1–8；Figure2','WACV2026','https://github.com/tori-hotaru/CanKD'),
'IGK2C65W': ('尚未实现','ResNet/ViT加attention字符query的STR教师学生；HR教师冻结',
 'visual focus、semantic contrastive、soft logits三种知识','L=λ1 CE+λ2 masked-normalized-feature cosine+λ3 character InfoNCE+λ4 KL(revised teacher,student)',
 '字符顺序query对齐semantic；teacher attention mask；TopK beam修正soft logits','原decoder非本项目CTC blank处理','字符query有效长度与beam路径概率，不是K4采样转写除长度',
 '配对HR/LR和标签；可用TextZoom','教师前向+attention/字符对比+TopK beam','高：SVTRv2 CTC没有原字符query解码器','E5-FD与K4 KD没有复现这三项；可借鉴但须记录CTC改写，不能称完整原法','3.2–3.4 Eq1–8','ACM MM2023','https://github.com/csguoh/KD-LTR'),
'4TQ5P3LX': ('尚未实现','分类教师学生均使用evidential CE训练',
 '一阶均值分布与二阶Dirichlet分布','e=exp(z), alpha=e+prior; KL(alpha_T/alpha_T0 || alpha_S/alpha_S0)+KL(Dir(alpha_T)||Dir(alpha_S))',
 '分类类维，不定义CTC字符/时间对齐','不处理CTC blank','无序列长度机制','不要求额外数据；但需训练evidential教师','重训教师/学生并数值稳定Dirichlet项','高','置信度加权、熵门控不是EKD；普通softmax权重不能直接冒充证据教师','3.1–3.3 evidential目标及训练步骤','ICCV2025','https://github.com/lyxiang-casia/EKD'),
'VNPDGPDL': ('已实现但与原论文有差异','分类软标签教师学生','温度软分布+真实标签','T² KL(softmax(z_T/T)||softmax(z_S/T)) + CE',
 '同类别；原文不解决CTC跨图对齐','原文无CTC blank；U协议增加blank/text均衡','原文无教师转写长度归一化','可用相同训练样本','U协议帧级温度KL已跑；TextZoom K4目标是另一个目标','低','只能把U协议称帧级CTC适配；E3-B不是Hinton原式','soft targets/temperature章节；reproduction/losses.py','arXiv2015',''),
'YIIUKSAX': ('尚未实现','宽浅教师→窄深FitNet+卷积regressor','中间hint预训练后再KD','0.5||u_hint-r(v_guided)||²；后续L_KD',
 '同空间区域和非线性，卷积regressor调形','无CTC blank','无序列长度机制','不必须新增数据','至少hint预训练与全模型KD两阶段','中','E5-FD不是FitNets：无该hint预训练与regressor方案','2.2 Eq3；2.3 Algorithm1','ICLR2015','https://github.com/adri-romsor/FitNets'),
'6WA7VV89': ('尚未实现','CNN教师→学生；可多层attention map','通道激活统计形成空间注意力','sum_j ||Q_S^j/||Q_S^j|| - Q_T^j/||Q_T^j||||；Q=sum_c |A_c|^p',
 '同空间尺寸或插值；不保证跨分辨率语义对应','不建模blank','无CTC长度','不必须新增数据','多层hook与map损失，通常较低','中','当前单层cosine/字形梯度mask不是原AT','3.1 activation-based transfer','ICLR2017','https://github.com/szagoruyko/attention-transfer'),
'KYP6Y2US': ('尚未实现','分类/度量学习教师学生特征','样本对距离与三元组夹角','Huber(d_T/mu_T,d_S/mu_S)+Huber(angle_T,angle_S)',
 '同batch样本身份对齐','无blank','需选择序列池化，不解决字符长短','不必须新增数据','O(B²)/三元组采样；特征投影非必需','中','原SKD Gram不是RKD距离/角度','3.2 distance-wise/angle-wise','CVPR2019','http://cvlab.postech.ac.kr/research/RKD/'),
'UG3LWMLW': ('尚未实现','教师学生倒数层表示+投影头/负样本机制','互信息下界的跨模型正负对比','maximize E_joint log h(T,S)+N E_marginal log(1-h(T,S))',
 '同样本为正、异样本为负；序列须定义池化','无blank','需序列特征压缩/掩码','不必须新增数据；需负样本/记忆库','额外embedding与负样本存储','中高','已有逐帧KL/Gram都不是CRD','3.1 contrastive objective','ICLR2020',''),
'X76BBFGI': ('尚未实现','教师多级特征；学生ABF融合支路','review不同深度特征+层级上下文','Ltask+lambda sum HCL(ABF(F_S),F_T)',
 '投影/插值；多尺度池化匹配','无blank','需处理动态空间宽度','不必须新增数据','多级hook、ABF与pyramid pooling','中','E5-FD单层项不构成ReviewKD','3.1–3.3 ABF/HCL','CVPR2021',''),
'4XKDEA46': ('尚未实现','分类教师学生logits','目标/非目标知识解耦','alpha KL([p_t,1-p_t]_T||..._S)+beta KL(p_T(non-target|non-target)||p_S(...))',
 '要求已知target class；CTC每帧target不唯一','目标类不是blank的同义词','CTC须另定帧/字符/序列目标','不必须新增数据','若有合法对齐则低；对齐部分另计','中','E3-A门控、E3-B置信度和RLD都不是DKD','3 Eq4–6及decoupled objective','CVPR2022',''),
'Y3D6JLH5': ('尚未实现','教师学生分类前表示+正交投影','保留学生内积结构的特征变换','P P^T=I；投影后的特征匹配+任务归一化',
 '通道正交投影；空间语义仍须对齐','无blank','未提供CTC时间对齐','不必须新增数据','Stiefel/正交重参数化训练支路','中','APCRD的梯度冲突投影不是VkD的特征正交投影','3.1 Eq1–4；3.2–3.4','CVPR2024',''),
'MSPQU5TX': ('尚未实现','分类教师学生logits；virtual relation模块','样本间与类别间关系、抑制异常关系','E_IS(i,j)=(z_i-z_j)/||z_i-z_j||；另构造class关系与virtual graph匹配',
 'batch/类别关系，非CTC时间','不处理blank','须先定义每图/每字符表征','不必须新增数据','B²C/C²B关系及额外virtual relation构造','中高','原U协议SKD Gram不是VRM；不能以关系蒸馏统称复现','5.1–5.4及Eq4','ICCV2025','https://github.com/VISION-SJTU/VRM'),
'NI8W9M7J': ('尚未实现','ViT教师学生；浅层投影+深层生成器','浅层模仿、深层masked token重建','Lori+alpha||F_Tearly-fc(F_Searly)||²+beta||M*(F_Tlast-G(mask(F_Slast)))||²',
 '同patch token布局；线性调通道','无blank','HR/LR需要空间对应与dynamic mask','原文ImageNet与下游数据；可现有配对适配','多层hook+mask生成器','中高','一次单层cosine失败不能排除ViTKD','3.1–3.3 Eq1–6','CVPR Workshops2024','https://github.com/yzd-v/cls_KD'),
'LE7HZQNC': ('尚未实现','教师特征作target、学生特征可重构支路','one-to-all target-aware feature transform','F_Sprime=softmax(sim(F_T,F_S)) F_S；再匹配F_T',
 '教师位置对应全部学生位置；层次策略降复杂度','无blank','可变token数可适配，非字符对齐保证','不必须新增数据','相关矩阵O(T_T*T_S)及层次变换','中高','TaT不是TATT超分网络；也不是普通点对点FD','3.1 Eq5–6及hierarchical approach','CVPR2022',''),
'P3DYWKJI': ('尚未实现','CNN GAP+FC等价改为1x1conv+GAP','类别激活图而非单一logit','CAM_k=sum_c W_kc F_c；匹配池化归一化CAM',
 '类别和空间图','无CTC blank处理','CTC分类头可产生字符响应但需定义时序掩码','不必须新增数据','额外CAM图与pool/normalize','中','字形敏感残差/最后层cosine不等价CAT','3.1 Eq1–4；3.2 CAT','CVPR2023',''),
'9SNF432I': ('尚未实现','不同编码器+各自EMA教师+MLP/T-head','自蒸馏和跨模型全局/局部语义','L_self+L_cross（全局MLP与cross-search token目标）',
 '双视图与cross-search语义关联','无CTC blank','无CTC长度定义','原文自监督图像训练','多模型EMA与额外head，明显高于单教师KD','高','两次同图对称KL不是MOKD','3.1–3.4与结构图','CVPR2023',''),
'Q67LF29I': ('尚未实现','分类教师学生或学生弱中间head','非目标归一化KD与定制self labels','-T_t log S_t - gamma*tau² sum_non-target N(T) log N(S)',
 'target class已知；自蒸馏另用弱head排序+Zipf软标签','非目标归一化不是删除blank','不是序列转写长度归一化','不必须新增数据','NKD低；USKD另需弱监督head','中','去除教师采样长度除法不是NKD的概率归一化','3.1 Eq4–5；3.2 Eq6–11','ICCV2023','https://github.com/yzd-v/cls_KD'),
'ZYXI9FHW': ('尚未实现','多模态学生+冻结单模态教师','特征/logit蒸馏与模态梯度优先级','L_S+alpha sum MSE(F_S,F_T)+beta sum KL(z_T,z_S)；SMP调节模态梯度',
 '模态语义表示','无CTC blank','无CTC字符对齐规则','需要原任务多模态输入','多教师与模态分支+梯度调节','高','APCRD范数限制/投影不等价G²D；HR/LR是质量域，非原多模态任务','3 Gradient-guided distillation/SMP','arXiv2025（正式venue未核实）',''),
'LHLFLRN6': ('不适合当前任务','语言/音频/视频完整教师→缺模态学生；Perceiver+fusion','CAFD关联特征蒸馏+MAR正则','L_task+L_CAFD+L_MAR（各项具体式见原文）',
 'Conv1D统一模态形状；样本相关性','无blank','模态长度先统一；不是CTC对齐','需要多模态情感数据','三模态encoder/fusion','高','原机制依赖缺失模态语义；不可直接作为STR KD复现','3.1–3.4','ICCV2025',''),
'EW2LU4DJ': ('部分实现','低光文字检测教师/学生；FPN→GTA→head','交替教师学生更新+逐模块冻结；多尺度特征与图拓扑损失','L_f+L_g+检测L_s；Algorithm1分模块交替更新（不是本项目标量lambda日程）',
 '检测尺度图与拓扑；非CTC字符时间','无CTC blank','无文字转写长度处理','原文MLT教师预训练+LATeD明暗/检测标注','教师也反传；100/50/50轮模块调度','高','只借鉴冻结/课程思想；当前HR/MR/LR、固定教师Stage-wise都非原论文复现','3.3；4.3 Eq9–14；Algorithm1；5.1.2','ACM MM2025',''),
'HFTGE5QP': ('部分实现','TSRN/STN等SR模型+文本识别评测','配对真实焦距HR/LR、图像重建','L_pixel+梯度/结构相关监督（原SR目标）；本项目只使用数据',
 '论文明确焦距裁剪存在不可避免错位；STN校正','评测recognizer可CTC；非blank KD','HR/LR配对不保证逐像素对齐','TextZoom来自RealSR/SR-RAW','数据已用；未复现其完整SR网络','中','支持空间不对齐风险；MSR同T不是语义对齐证据','3数据来源与4 SR网络','ECCV2020',''),
'FH34RHC5': ('尚未实现','TPG识别器→Transformer TP interpreter→SR','文本先验对齐图像空间并重建','f_P=TPG(LR)；f_TM=TPI(f_P,f_I)；SR重建目标',
 '文本先验序列与二维图像cross-attention','TPG包含blank但非blank偏差蒸馏','先验l与图像h*w跨注意力','需要配对SR监督','部署有SR/先验模块，成本增加','高','违反本轮只保留Tiny推理结构约束；仅相关工作','3.1–3.2','CVPR2022','https://github.com/mjq11302010044/TATT'),
'W4ANW4PE': ('尚未实现','SR网络+预训练stroke recognizer训练期指导','笔画注意力引导超分','SR图像目标+stroke-aware attention一致性',
 '人工笔画分解与stroke attention','不解决CTC blank','笔画与字符长度不同','需笔画规则与预训练识别器','额外SR网络；训练stroke teacher','高','原网络不满足仅Tiny推理；训练期指导可借鉴但未实现','摘要与Stroke-Focused Module方法','AAAI2022（库中2021为预印本）','https://github.com/FudanVI/FudanOCR'),
'XFDHPSFW': ('尚未实现','STN+TBSRN超分+recognizer训练指导','pixel/position/content三路SR监督','L_pixel+L_attention+weighted CE_content',
 'STN；HR/SR注意力位置对照','未给CTC blank特设','字符序列内容监督','需要HR/LR与识别标签','部署SR模型额外成本','高','不等于当前训练期HR辅助；本轮不移植SR部署','3.1–3.3','CVPR2021',''),
'5RIERAVT': ('部分实现','LLIE增强+LoRA OCR；发布LSTR/ESTR','低光图像增强及识别适配，非本文CTC KD','暗化/噪声/渐晕合成+LLIE+识别微调',
 '低光图像/转写','不专门处理CTC blank','OCR模型各自token/字符规则','LSTR合成IC15/IIIT/WordArt；ESTR60实景','只完成ESTR适配评估，未复现整条LLIE+LoRA','高','ESTR有积极小样本信号；已暴露不能称独立盲测','3.1数据构造与3.2模型','arXiv2026','https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset'),
'WVE4SPV4': ('不适合当前任务','低光文字检测器/拓扑建模','LATeD检测与空间约束','L_detection+spatial constraints',
 '文本组件空间约束','无CTC blank','检测任务不转写','需要检测框/多边形标注','独立检测训练任务','高','数据背景；不能用检测F1证明文字识别KD','3.1–3.2；4 benchmark','arXiv2024（正式venue未核实）',''),
'6DJTBRK7': ('不适合当前任务','多尺度patch DDPM增强→识别','低光图像恢复','E lambda(sigma)||D(y+n;sigma)-y||²',
 '多尺度patch拼接与条件曝光','非CTC损失','无CTC长度处理','配对低光恢复数据','扩散训练/多尺度推理成本高','高','需部署恢复网络，不是保持Tiny的训练期KD','3.1 Eq1及多尺度pipeline','arXiv2023（正式venue未核实）',''),
'S3R9SURN': ('不适合当前任务','低光/edge双encoder U-Net+Edge-Att','图像/SSIM/检测/edge多任务恢复','L_recons+L_MSSSIM+L_detection+L_edge',
 '图像和edge空间对齐','无CTC blank','无序列长度','配对曝光、edge及检测监督','推理有恢复模型','高','仅相关工作；不能把当前R组件视作该完整方法','3.1–3.3 Eq1–2','arXiv2024（正式venue未核实）','https://github.com/chunchet-ng/Text-in-the-Dark'),
'SDPCFB9B': ('不适合当前任务','持续学习的去天气恢复模型/多教师','degradation-aware multilateral distillation，稳定旧域/学习新域','L_restoration+L_degradation-aware-distill（非CTC）',
 '图像退化/背景表示','无blank','无字符序列长度','需多天气clean/degraded分期数据','多teacher与连续session；不是一次TextZoom微调','高','未来跨退化可参考；本轮任务/输出不兼容','3 motivation；4.1 overall pipeline','年份/venue未核实',''),
'2YPHCCLT': ('不适合当前任务','深度teacher/student+DepthAnythingV2与退化生成','多粒度depth/ordinal/feature指导','L=L_d+lambda1 L_r+lambda2 L_c',
 '深度空间几何、相邻视频/pose','无blank','无字符序列','需相邻帧/内参、多天气生成与深度teacher','扩散LoRA+深度模型多教师','高','不能直接移植OCR；任务监督和几何假设不同','3.1–3.3 Eq1–5','年份/venue未核实',''),
'J5M7KT7V': ('不适合当前任务','ViT图像→单token→V2S解码器','单token压缩与序列生成，非KD','z=MAM(Enc(x)); y=V2S(z)',
 '位置embedding/通道注意力','非CTC blank','生成序列长度','原STR数据','改变推理decoder','高','背景架构；不纳入当前固定Tiny迁移','3.1–3.3','CVPR2024',''),
'QA2WNJAD': ('不适合当前任务','TrOCR/PARSeq多规模','模型/数据/计算扩展规律','模型规模/数据量/性能的经验拟合（非KD损失）',
 '各自encoder-decoder规则','非CTC blank','随各模型序列定义','大型REBU-Syn','大规模预训练对照，超出本轮','高','提醒不能把参数量和监督信息价值混为一谈','3.1 model scaling与data scaling','CVPR2024',''),
'WPD847NS': ('不适合当前任务','KD综述，覆盖多教师/在线/跨模态等','方法分类与研究综述','不适用：非单一待复现算法',
 '按被综述方法各异','不是CTC blank干预','不是统一序列长度算法','不适用','阅读背景，无单一训练复杂度','不适用','可组织相关工作，不能当一种已跑KD','综述分类/方法章节','IJCV2022',''),
'M7B3HD6D': ('尚未实现','未读取全文，无法可靠确认','未读取全文，不能按标题补写','未核实',
 '未核实','未核实','未核实','未核实','未核实','待全文','库有条目但无可读索引全文；不进入优先复现清单','仅元数据；全文缺失','ECCV2026（库记录，未核实）',''),
}


SUPPLEMENTS = [
 dict(key='public-DCTC',title='Self-distillation Regularized Connectionist Temporal Classification Loss for Text Recognition: A Simple Yet Effective Approach',year='2024',venue='AAAI',DOI='10.1609/aaai.v38i7.28575',url='https://arxiv.org/abs/2308.08806',code='https://github.com/zzyhlyoko/DCTC',
  structure='CTC单模型，GT作为oracle teacher，无独立大模型',target='由CTC梯度估计MAP逐帧潜标签并自蒸馏',formula='G=dL_CTC/dU；z*=argmin_c G(c,t)/P(c,t)；L=L_CTC+lambda CE(P,stopgrad(z*))',alignment='GT条件的梯度/概率比；不是直接取最大后验/贪心时间步',blank='潜标签词表包含blank；不等于删除blank帧',length='CTC原生多路径；监督序列L与输出T不同',extra_data='原有图文标注即可',complexity='每步求CTC对logits梯度并detach潜标签；无需教师前向',difficulty='中：需审计reduction、梯度缩放与数值稳定',applicability='高相关；DLRG字符池化/一致性KL并未实现它',classification='尚未实现',evidence='downloads/dctc.txt Methods Eq1–9；AAAI元数据',file='dctc.txt'),
 dict(key='public-blank2025',title='Analyzing the Importance of Blank for CTC-Based Knowledge Distillation',year='2025',venue='arXiv/语音论文（正式venue以来源为准）',DOI='10.48550/arXiv.2506.01503',url='https://arxiv.org/abs/2506.01503',code='https://github.com/rwth-i6/returnn-experiments',
  structure='HuBERT CTC教师→轻量ASR学生',target='逐帧KD中选择哪些blank位置应保留',formula='L_KD=sum_{t in M} KL(p_T(t)||p_S(t)); M含非blank及两侧固定n邻帧',alignment='语音相同输入帧；OCR跨分辨率要另核验帧对应',blank='对称邻域选择/trim/概率阈值/随机选择均有对照，不是全删blank',length='按被选时间帧，不是按教师采样转写长度',extra_data='原文TED-LIUMv2/LibriSpeech；去CTC标签后可无转写',complexity='教师前向+帧mask，较低',difficulty='中：对齐与归一化公平性是移植难点',applicability='直接相关但仅解释帧级KD；不能拿来直接证明K4序列KD的原因',classification='尚未实现',evidence='downloads/hilmes2025.txt §3.1–3.2.2；作者PDF',file='hilmes2025.txt'),
 dict(key='public-guided2019',title='Guiding CTC Posterior Spike Timings for Improved Posterior Fusion and Knowledge Distillation',year='2019',venue='Interspeech',DOI='10.21437/Interspeech.2019-1952',url='https://www.isca-archive.org/interspeech_2019/kurata19_interspeech.html',code='',
  structure='已有guide CTC模型指导新CTC模型的spike timing',target='先对齐尖峰时间，便于posterior fusion/KD',formula='L_CTC+lambda L_guided（guide非blank mask引导spike位置）',alignment='显式改变被训练模型的尖峰时刻',blank='guide mask区分blank/nonblank',length='要求共同时间轴；不是只匹配文本长度',extra_data='已有语音标注与guide模型',complexity='先训练guide，再受引导训练其他模型',difficulty='高：HR/LR时间轴和教师训练都需控制',applicability='文献机制相关；当前教师冻结、无引导训练，不是已实现',classification='尚未实现',evidence='downloads/guidedctc.txt guided CTC训练章节',file='guidedctc.txt'),
 dict(key='public-selfalign2024',title='Guiding Frame-Level CTC Alignments Using Self-knowledge Distillation',year='2024',venue='Interspeech',DOI='10.21437/Interspeech.2024-363',url='https://arxiv.org/abs/2406.07909',code='',
  structure='共享encoder浅层中间CTC head学生、深层CTC head教师',target='共享层减小对齐分歧，再深→浅stopgrad帧级CE',formula='(1-alpha)L_CTC+alpha(L_iCTC+CE(stopgrad(p_deep),p_shallow)); alpha有定平均值调度',alignment='共享输入/共享前l层；不是两个独立DropPath前向',blank='原文不mask blank，并有对照',length='共同encoder时间轴',extra_data='LibriSpeech及预训练HuBERT/WavLM；OCR可用现有图文',complexity='一条共享encoder+中间head，训练支路增加',difficulty='中高：中间head会改变训练监督，不等于现成Tiny/Base',applicability='训练期中间支路可考虑；需明确部署选哪层、不能冒充Base→Tiny',classification='尚未实现',evidence='downloads/selfalign2024.txt §3 Eq7–8及schedule',file='selfalign2024.txt'),
 dict(key='public-seqkd2016',title='Sequence-Level Knowledge Distillation',year='2016',venue='EMNLP',DOI='10.18653/v1/D16-1139',url='https://aclanthology.org/D16-1139/',code='',
  structure='序列生成教师学生',target='beam近似教师序列分布；Seq-KD/Seq-Inter等',formula='-sum_y P_T(y|x) log P_S(y|x)，再用beam/mode等近似',alignment='整个转写作为目标，非同帧匹配',blank='原NMT无CTC blank',length='并不规定本项目逐采样CTC目标除以L_sample',extra_data='原任务平行语料；通常同训练样本',complexity='教师beam生成及学生序列训练',difficulty='中：CTC适配与长度权重必须另记',applicability='当前K4 MC+采样长度除法是自定义变体，不是原文精确复现',classification='已实现但与原论文有差异',evidence='downloads/sequencekd.txt sequence-level formulation/approximations',file='sequencekd.txt'),
 dict(key='public-RLD',title='Knowledge Distillation with Refined Logits',year='2025',venue='ICCV',DOI='',url='https://openaccess.thecvf.com/content/ICCV2025/html/Sun_Knowledge_Distillation_with_Refined_Logits_ICCV_2025_paper.html',code='https://github.com/zju-SWJ/RLD',
  structure='分类教师学生logits',target='sample confidence+masked correlation',formula='SC对齐教师最大类置信度与学生GT置信度；MC屏蔽教师中不低于GT的类再蒸馏',alignment='原文class target；项目U协议另加教师GT强制对齐',blank='原文无blank；项目blank/text分组平权',length='项目按图GT文本帧适配，非原论文设计',extra_data='CIFAR100/ImageNet；本项目U使用现有图文',complexity='U协议多教师前向/CTC强制对齐',difficulty='已有适配，不能推广为TextZoom全方法失败',applicability='仅U协议跑过；后期TextZoom K4序列KD不是RLD',classification='已实现但与原论文有差异',evidence='原论文/作者RLD.py d54578f；reproduction/losses.py与docs/protocol.md'),
 dict(key='public-SKD',title='Streamlined Knowledge Distillation',year='2026',venue='CVPR',DOI='',url='https://openaccess.thecvf.com/content/CVPR2026/html/Jeong_Streamlined_Knowledge_Distillation_CVPR_2026_paper.html',code='https://github.com/HyunJunSik/StreamLined',
  structure='分类教师学生归一化logits',target='instance KL+direction Gram Mahalanobis',formula='KL+||Cholesky(Cov+lambda I)^(-1)(Gram_T-Gram_S)||；详见原文Eq3–12',alignment='项目GT文本帧池化成每图94维，再比较B×B关系',blank='原文无CTC blank；项目池化前排除blank通道',length='项目变长帧池化是新适配',extra_data='原分类数据；本项目U图文',complexity='关系矩阵+协方差Cholesky与三角求解',difficulty='已有论文式CTC适配，官方code与论文式有记录差异',applicability='仅U协议做过，不能把TextZoom负结果归给原SKD',classification='已实现但与原论文有差异',evidence='官方17f42c6；项目docs/protocol.md SKD paper/code discrepancy'),
 dict(key='public-RDrop',title='R-Drop: Regularized Dropout for Neural Networks',year='2021',venue='NeurIPS',DOI='',url='https://arxiv.org/abs/2106.14448',code='https://github.com/dropreg/R-Drop',
  structure='同一网络两次随机前向',target='任务loss平均+对称输出KL',formula='0.5(Lsup1+Lsup2)+lambda/2[KL(p1||p2)+KL(p2||p1)]',alignment='同输入同T，仍不能保证CTC潜在字符spike语义完全一致',blank='原式无CTC blank特设；项目全帧全类别',length='本项目按时间/类别reduce规则记录',extra_data='无需新数据',complexity='两次学生前向/反向',difficulty='已做CTC适配',applicability='Consistency-DualLR是R-Drop类适配；非原论文完整多任务复现',classification='已实现但与原论文有差异',evidence='论文原式；reproduction/textzoom/drop_path/consistency_loss.py'),
]

FIELDS=['title','year','venue','DOI','url','code','structure','target','formula','alignment','blank','length','extra_data','complexity','difficulty','applicability','classification','evidence']


def main():
    folder=OUT/'literature';bundle=read(folder/'zotero-bundle.json')
    items={x['key']:x['data'] for x in bundle['items']['value']};rows=[]
    assert len(REVIEWS)==40 and set(REVIEWS)==set(bundle['selected_keys'])
    for key,values in REVIEWS.items():
        d=items[key]
        classification,structure,target,formula,alignment,blank,length,extra,complexity,difficulty,applicability,evidence,venue,code=values
        files=sorted(folder.glob(key+'-*.txt'))
        year=re.search(r'(?:19|20)\d{2}',str(d.get('date') or ''))
        row=dict(key=key,title=d['title'],year=year.group() if year else '未核实',venue=venue,
          DOI=d.get('DOI') or '',url=d.get('url') or '',code=code or '未确认官方地址',structure=structure,target=target,
          formula=formula,alignment=alignment,blank=blank,length=length,extra_data=extra,complexity=complexity,
          difficulty=difficulty,applicability=applicability,classification=classification,evidence=evidence,
          fulltext_readable=bool(files),fulltext_sha256={f.name:sha(f) for f in files},
          metadata_status='库记录与已读PDF；未核实项明记，不据标题补造元数据')
        if key=='4TQ5P3LX':
            row.update(year='2025',url='https://openaccess.thecvf.com/content/ICCV2025/html/Xiang_Evidential_Knowledge_Distillation_ICCV_2025_paper.html',metadata_status='CVF正式页面核实年/venue；未写回Zotero')
        if key=='EW2LU4DJ':row.update(DOI='10.1145/3746027.3754505',url='https://doi.org/10.1145/3746027.3754505')
        if key=='W4ANW4PE':row['year']='2022（预印本2021）'
        rows.append(row)
    for source in SUPPLEMENTS:
        row=dict(source,fulltext_readable=bool(source.get('file')),
            metadata_status='库外官方论文/作者代码补充；不代表原库已有条目')
        if row.get('file'):row['fulltext_sha256']={row['file']:sha(folder/'downloads'/row['file'])}
        rows.append(row)
    save('literature/method-audit.json',dict(rows=rows,counts=dict(collections.Counter(r['classification'] for r in rows)),
      coverage=dict(library_items=len(items),selected=40,indexed_fulltexts=39,missing_fulltext=['M7B3HD6D'],public_supplements=len(SUPPLEMENTS)),
      limits=['其余31条仅检索范围筛选，不宣称逐篇阅读全文。','原库date可为预印本版本日期；正式年份看venue字段。',
      '公式为简写，完整原式/符号/归一化以所列章节和作者代码为准。','已实现但有差异不等于原论文官方任务完整复现。']))
    export('literature/method-audit.csv',[{k:(json_value(r.get(k)) if isinstance(r.get(k),(dict,list)) else r.get(k,'')) for k in ['key']+FIELDS+['fulltext_readable','metadata_status']} for r in rows])
    md=['# 文献方法审计：代码与实际目标对照','',
      '只读连接 Zotero；71 条主条目中选择40篇相关文献，39篇有索引全文、1篇缺全文；另列8篇库外补充。未宣称其余31篇已逐篇审读。全文快照仅保存在本机并加入忽略规则，不随代码发布。',
      '', '公式是便于比较的简写；复现必须回到原式、章节和作者代码。分类中的“有差异”必须与完整复现区分。复杂度、复现难度与适用性含本项目的工程判断，并非原文已验证的OCR迁移结果。', '',
      '| 文献 | 实现状态 | 与当前项目的关键区别 |','|---|---|---|']
    for r in rows:md.append(f"| {r['title']} | {r['classification']} | {r['applicability']} |")
    for r in rows:
        md.extend(['',f"## {r['key']} · {r['title']}",''])
        for k in FIELDS[1:]:md.append(f"- **{k}**：{r.get(k,'未核实') or '未核实'}")
        md.append(f"- **全文与证据**：{'已取得可读全文/方法段落' if r['fulltext_readable'] else r['metadata_status']}；{r['evidence']}")
    (folder/'文献方法对照.md').write_text('\n'.join(md)+'\n')
    print('LITERATURE',len(rows),dict(collections.Counter(r['classification'] for r in rows)))


def json_value(value):
    import json
    return json.dumps(value,ensure_ascii=False)


if __name__=='__main__':main()
