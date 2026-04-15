# Derivatives Pricing & Calibration Lab

一个面向金融数学与量化研究的衍生品定价实验室，覆盖 Black-Scholes、二叉树、美式期权、Monte Carlo、隐含波动率反推与波动率曲面插值。

这个项目强调数值定价、模型校准与风险解释能力，而不是单纯堆叠页面组件。第一版聚焦于经典模型的可验证实现，并配套单元测试与轻量演示入口。

## 技术栈

- Python
- NumPy / Pandas / SciPy
- Plotly
- Streamlit
- pytest

## 第一版功能

- Black-Scholes 欧式期权定价
- Delta / Gamma / Vega / Theta / Rho Greeks 计算
- CRR Binomial Tree 美式期权定价
- Monte Carlo 香草 / 亚式 / 敲出期权估值
- 隐含波动率反推
- 波动率曲面插值与可视化

## 项目结构

```text
derivatives-pricing-calibration-lab/
├── app.py
├── data/
│   ├── README.md
│   └── sample_vol_surface.csv
├── notebooks/
│   └── README.md
├── src/
│   └── derivatives_pricing_calibration_lab/
│       ├── __init__.py
│       ├── binomial.py
│       ├── black_scholes.py
│       ├── implied_volatility.py
│       ├── models.py
│       ├── monte_carlo.py
│       └── vol_surface.py
└── tests/
    ├── conftest.py
    ├── test_binomial.py
    ├── test_black_scholes.py
    ├── test_implied_volatility.py
    ├── test_monte_carlo.py
    └── test_vol_surface.py
```

## 快速开始

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
streamlit run app.py
```

## 验证重点

- 解析解与已知理论值是否一致
- Binomial Tree 对欧式 / 美式期权的数值稳定性
- Monte Carlo 结果是否满足常识性不等式
- 隐含波动率反推能否恢复市场输入
- 波动率曲面插值是否能回到观测点附近

## 后续迭代方向

- Heston / Local Vol / SVI 曲面拟合
- Delta hedging PnL 模拟
- 市场行情接入与真实期权链校准
- Notebook 研究报告与参数敏感性分析
