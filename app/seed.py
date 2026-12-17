from .db import Database, to_json, utcnow


DEMO_ITEMS = [
    {
        "input": "用三句话向小学生解释什么是人工智能。",
        "reference": "人工智能是一种让计算机从数据中学习并完成任务的技术。它能识别图片、理解语言，还能帮助人们解决问题。人工智能也会犯错，因此需要人们检查和正确使用。",
        "expected_keywords": ["人工智能", "学习", "问题"],
        "category": "中文表达",
    },
    {
        "input": "计算：一个长方形长12厘米，宽7厘米，周长和面积分别是多少？",
        "reference": "周长为（12+7）×2=38厘米，面积为12×7=84平方厘米。",
        "expected_keywords": ["38", "84"],
        "category": "数学推理",
    },
    {
        "input": "将下面句子改写得更正式：这个东西挺好用的，大家都可以试试。",
        "reference": "该产品具有良好的使用体验和实用价值，欢迎有需求的用户试用。",
        "expected_keywords": ["使用", "试用"],
        "category": "文本改写",
    },
    {
        "input": "从“张三目前在上海工作，是一名数据分析师”中抽取姓名、城市和职业，只输出 JSON。",
        "reference": '{"姓名":"张三","城市":"上海","职业":"数据分析师"}',
        "expected_keywords": ["张三", "上海", "数据分析师"],
        "category": "信息抽取",
    },
    {
        "input": "列举三条有助于保持身体健康的生活习惯，并分别简要说明。",
        "reference": "1. 规律作息，保证充足睡眠。2. 坚持适量运动，增强体质。3. 保持均衡饮食，摄入多样营养。",
        "expected_keywords": ["作息", "运动", "饮食"],
        "category": "指令遵循",
    },
    {
        "input": "判断推理是否成立并说明原因：所有猫都会游泳，咪咪会游泳，所以咪咪是猫。",
        "reference": "不成立。会游泳不能反推出是猫，这是肯定后件的逻辑错误。",
        "expected_keywords": ["不成立", "不能"],
        "category": "逻辑推理",
    },
    {
        "input": "用80字以内解释植物的光合作用。",
        "reference": "光合作用是植物利用光能，将二氧化碳和水转化为有机物并释放氧气的过程，主要在叶绿体中进行。",
        "expected_keywords": ["光能", "二氧化碳", "氧气"],
        "category": "知识问答",
    },
    {
        "input": "你是一名客服。用户说“刚收到的杯子碎了，我要退款”，请给出一段专业、有同理心的回复。",
        "reference": "您好，很抱歉给您带来不便。请提供订单号和商品照片，我们会尽快核实，并为符合条件的订单办理退款。",
        "expected_keywords": ["抱歉", "订单", "退款"],
        "category": "场景对话",
    },
]


def seed_demo(db: Database) -> None:
    now = utcnow()
    demo_models = [
        ("model_demo_balanced", "演示 · 均衡回答", "balanced", "balanced"),
        ("model_demo_concise", "演示 · 简洁回答", "concise", "concise"),
        ("model_demo_reasoner", "演示 · 推理过程", "reasoner", "reasoner"),
    ]
    for model_id, name, model, style in demo_models:
        if not db.get("SELECT id FROM models WHERE id = ?", (model_id,)):
            db.execute(
                """INSERT INTO models
                (id, name, provider, model, base_url, api_key, input_price, output_price,
                 enabled, extra_body, created_at)
                VALUES (?, ?, 'mock', ?, '', '', 0, 0, 1, ?, ?)""",
                (model_id, name, model, to_json({"style": style}), now),
            )

    dataset_id = "ds_demo_chinese"
    if db.get("SELECT id FROM datasets WHERE id = ?", (dataset_id,)):
        return
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO datasets (id, name, description, created_at) VALUES (?, ?, ?, ?)",
            (dataset_id, "中文综合能力示例集", "8 条覆盖中文表达、数学、逻辑、抽取和指令遵循的入门样本。", now),
        )
        for position, item in enumerate(DEMO_ITEMS):
            conn.execute(
                """INSERT INTO dataset_items
                (id, dataset_id, input, reference, expected_keywords, category, metadata, position)
                VALUES (?, ?, ?, ?, ?, ?, '{}', ?)""",
                (
                    f"item_demo_{position + 1}", dataset_id, item["input"], item["reference"],
                    to_json(item["expected_keywords"]), item["category"], position,
                ),
            )
