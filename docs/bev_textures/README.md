# RiskOcc4D-Lite BEV 贴图说明

## 文件清单

| 编码 | 类别 | 最终文件 | 说明 |
|---|---|---|---|
| - | 路面背景 | `01_asphalt_background_final.png` | 深灰沥青纹理，满幅铺底；非透明底。 |
| 0 | 车 car | `02_car_final.png` | 银灰轿车俯视，透明底。 |
| 1 | 公交 bus | `03_bus_final.png` | 棕黄公交俯视，透明底。 |
| 2 | 卡车 truck | `04_truck_final.png` | 橙棕货箱卡车俯视，透明底。 |
| 3 | 挂车 trailer | `05_trailer_final.png` | 牵引头 + 长挂斗俯视，透明底。 |
| 4 | 行人 pedestrian | `06_pedestrian_final.png` | 红色上衣行人俯视剪影，透明底。 |
| 5 | 自行车 bicycle | `07_bicycle_final.png` | 蓝色车架自行车俯视，透明底。 |
| 6 | 摩托 motorcycle | `08_motorcycle_final.png` | 紫色摩托俯视，透明底，不含骑手。 |

## 使用注意

1. 目标贴图按 box 几何中心作为旋转原点；摆放时按 `length / width` 缩放，再按 yaw 旋转。
2. 像素尺寸可按 `米数 ÷ 0.6` 换算：BEV 网格为 0.6 m/格。
3. 本批素材为 AI 生成，边缘与比例仅供原型可视化；正式渲染前建议人工复核朝向、轮廓和尺寸比例。
4. 原始未抠图版本、重生成中间版本保留在同目录，便于回溯。
