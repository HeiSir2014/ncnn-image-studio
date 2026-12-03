import fs from "node:fs";
import path from "node:path";

interface BenchTask {
  id: number;
  category: string;
  title: string;
  mode: "t2i" | "edit";
  aspect: string; // e.g. "1:1", "16:9", "9:16", "4:3", "3:4", "21:9"
  draftPrompt: string;
  /** For edit tasks: IDs of earlier tasks whose generated images are used as <image1>, <image2> */
  refTaskIds?: number[];
}

const TASKS: BenchTask[] = [
  // ==================== 1. 电影剧照 (01-08) ====================
  { id: 1, category: "电影", title: "王家卫香港雨夜霓虹", mode: "t2i", aspect: "16:9", draftPrompt: "王家卫电影剧照风格，1990年代香港旺角雨夜街头，穿墨绿旗袍的东亚女子撑透明雨伞回眸，湿漉漉的柏油路倒映红绿霓虹招牌，35mm胶片颗粒，浅景深" },
  { id: 2, category: "电影", title: "科幻太空站舱外实拍", mode: "t2i", aspect: "16:9", draftPrompt: "诺兰硬核科幻电影剧照，宇航员悬浮在巨大的旋转太空站外侧维修太阳能板，下方是弧形蔚蓝地球与大气层辉光，IMAX 70mm写实摄影，强对比自然太阳光" },
  { id: 3, category: "电影", title: "美国西部黄昏荒野", mode: "t2i", aspect: "16:9", draftPrompt: "经典西部片电影剧照，孤独牛仔骑马站在红岩峡谷高处俯瞰远方扬尘的小镇，落日金色逆光拉长剪影，35mm变形宽银幕镜头，尘土飞扬" },
  { id: 4, category: "电影", title: "黑色电影侦探办公室", mode: "t2i", aspect: "16:9", draftPrompt: "1940年代好莱坞黑色电影剧照，百叶窗投射出凌厉光影条纹在烟雾缭绕的侦探办公室里，穿风衣戴礼帽的男人站在桌前看线索照片，高对比黑白胶片质感" },
  { id: 5, category: "电影", title: "北欧雪原公路电影", mode: "t2i", aspect: "16:9", draftPrompt: "文艺公路电影剧照，一辆复古红色旅行车停在冰岛白雪皑皑的无尽公路边，车灯在暮蓝暴风雪中亮起，孤独感与电影青橙色调" },
  { id: 6, category: "电影", title: "赛博东京地下居酒屋", mode: "t2i", aspect: "16:9", draftPrompt: "电影级赛博朋克剧照，东京雨夜窄巷深处冒着热气的深夜拉面摊，穿黑色机能夹克的男子低头吃面，蒸汽与全息广告蓝粉灯光交织，50mm定焦" },
  { id: 7, category: "电影", title: "中世纪古堡烛光密谋", mode: "t2i", aspect: "16:9", draftPrompt: "史诗历史剧电影剧照，阴暗的中世纪石砌城堡大厅，长木桌上插满滴蜡烛台，两位身披绒毛斗篷的贵族低声交谈，伦勃朗式明暗打光" },
  { id: 8, category: "电影", title: "复古胶片夏日海边电车", mode: "t2i", aspect: "16:9", draftPrompt: "日本夏季青春电影剧照，镰仓海边十字路口，绿色复古江之电电车驶过，穿白衬衫的少年推着自行车等待，蔚蓝大海与盛夏积雨云，柯达Portra 400胶片" },

  // ==================== 2. 动漫二次元 (09-16) ====================
  { id: 9, category: "动漫", title: "新海诚黄昏电车站台", mode: "t2i", aspect: "16:9", draftPrompt: "新海诚动画电影风格，海滨无人电车站台，粉紫色晚霞与巨大发光积雨云倒映在平静海面，穿水手服的少女背着书包眺望远方列车，极致光影与镜头光晕" },
  { id: 10, category: "动漫", title: "吉卜力夏日山谷面包店", mode: "t2i", aspect: "16:9", draftPrompt: "宫崎骏吉卜力手绘动画风格，绿意盎然的山坡小镇，挂满鲜花与常春藤的木质面包屋，蓝天白云下微风吹动晾晒的床单，一只黑猫趴在窗台打盹，温暖水彩背景" },
  { id: 11, category: "动漫", title: "90年代复古赛璐璐机车", mode: "t2i", aspect: "4:3", draftPrompt: "1990年代日本OVA复古赛璐璐动画风格，银发少女骑着红色未来感重型机车停在高速高架桥上，背景是夕阳下的巨型都市天际线，手绘线条与胶片柔光" },
  { id: 12, category: "动漫", title: "暗黑奇幻动漫剑士", mode: "t2i", aspect: "3:4", draftPrompt: "高精度日系暗黑奇幻动画插画，白发红瞳女剑士立于崩塌的哥特教堂屋顶，猩红满月在身后，黑色披风与发光蓝色魔法符文随风飘舞" },
  { id: 13, category: "动漫", title: "樱花飞舞校园走廊", mode: "t2i", aspect: "16:9", draftPrompt: "京阿尼细腻日系动画风格，春季放学后的教室靠窗走廊，温暖斜阳照进落地窗，樱花花瓣飘入室内，木地板反光与尘埃粒子，治愈清透配色" },
  { id: 14, category: "动漫", title: "赛博朋克机能少女立绘", mode: "t2i", aspect: "3:4", draftPrompt: "潮流二次元赛博插画，戴发光透明耳机和荧光黄防风外套的酷女孩站在霓虹自动贩卖机前，精致机械臂细节，高饱和撞色，Pixiv顶流画师水准" },
  { id: 15, category: "动漫", title: "手绘童话水彩森林狐狸", mode: "t2i", aspect: "1:1", draftPrompt: "日系绘本水彩插画，戴红色围巾的小狐狸提着温暖的煤油灯走在下雪的松树林小径上，细腻水彩纸纹与晕染笔触，治愈童话感" },
  { id: 16, category: "动漫", title: "机甲驾驶员座舱视角", mode: "t2i", aspect: "16:9", draftPrompt: "高达风格硬核科幻动漫画面，年轻女驾驶员身穿紧身驾驶服坐在全息环绕的巨型机甲驾驶舱内，透明HUD投影作战数据，舱外是火星轨道激战火光" },

  // ==================== 3. 游戏原画与3D (17-24) ====================
  { id: 17, category: "游戏", title: "魂系暗黑史诗Boss殿堂", mode: "t2i", aspect: "16:9", draftPrompt: "艾尔登法环风格3A游戏概念原画，宏伟破败的黄金灰烬大教堂内部，渺小的披风骑士面对百米高的燃烧铠甲巨神，史诗级尺度对比，电影级体积雾" },
  { id: 18, category: "游戏", title: "UE5写实开放世界遗迹", mode: "t2i", aspect: "16:9", draftPrompt: "虚幻引擎5次时代写实游戏实机画面，被热带藤蔓吞没的古代巨石神庙，清澈瀑布倾泻入碧绿水潭，冒险者背着弓箭站在悬崖木桥上，全局光照Lumen" },
  { id: 19, category: "游戏", title: "16-bit高清像素RPG小镇", mode: "t2i", aspect: "16:9", draftPrompt: "八方旅人HD-2D高清像素艺术风格，夜晚温暖灯火的奇幻海港小镇，石板路、酒馆招牌、停泊木船与海面像素光影反射，微缩移轴景深" },
  { id: 20, category: "游戏", title: "等距视角奇幻魔法浮岛", mode: "t2i", aspect: "1:1", draftPrompt: "精致3D等距视角游戏场景模型，一座漂浮在云端的微型魔法学院岛屿，带尖顶天文台、旋转楼梯、发光蓝色水晶瀑布与迷你飞艇，Blender Octane渲染" },
  { id: 21, category: "游戏", title: "国风武侠竹海轻功对决", mode: "t2i", aspect: "16:9", draftPrompt: "3A东方武侠游戏概念原画，晨雾弥漫的无边翠绿竹海之巅，白衣剑客与黑衣刺客踏竹而立，剑气激起漫天竹叶与水珠，动态电影构图" },
  { id: 22, category: "游戏", title: "废土末日荒漠改装车营地", mode: "t2i", aspect: "16:9", draftPrompt: "疯狂麦克斯风格废土游戏概念原画，夕阳沙尘暴中的锈铁堡垒营地，武装越野改装车停在篝火旁，金属做旧纹理与滚滚黑烟" },
  { id: 23, category: "游戏", title: "星际战舰指挥舰桥", mode: "t2i", aspect: "16:9", draftPrompt: "科幻3A游戏场景原画，宏大流线型的星际母舰指挥舰桥，全景落地观察窗外是紫色星云与编队战舰，中央全息星图散发幽蓝冷光" },
  { id: 24, category: "游戏", title: "卡通渲染奇幻冒险宝箱", mode: "t2i", aspect: "1:1", draftPrompt: "塞尔达旷野之息风格卡通渲染游戏画面，绿草如茵的山丘古树下，一个散发金色光芒的古老雕刻宝箱，远方是雪山与云海，清澈手绘贴图" },

  // ==================== 4. AI短剧（竖屏9:16核心资产）(25-34) ====================
  { id: 25, category: "AI短剧", title: "现代都市女主定妆照", mode: "t2i", aspect: "9:16", draftPrompt: "竖幅写实电影级人像定妆照，24岁东亚年轻女性，温柔明艳五官，栗色微卷长发，穿米白色羊绒风衣内搭真丝衬衫，站在现代都市CBD落地窗前，柔和自然光，皮肤毛孔真实" },
  { id: 26, category: "AI短剧", title: "现代都市男主定妆照", mode: "t2i", aspect: "9:16", draftPrompt: "竖幅写实影视人像定妆照，28岁英俊东亚男性，利落黑色短发，剑眉星目，身穿剪裁考究的深灰高定西装白衬衫，微侧身看向镜头，高级电影布光" },
  { id: 27, category: "AI短剧", title: "古装仙侠红衣女主定妆", mode: "t2i", aspect: "9:16", draftPrompt: "竖幅古装剧写实剧照，绝美东亚古装女子身穿刺绣暗纹正红汉服大氅，乌发插金步摇，在漫天大雪的红墙宫阙前执伞回眸，眉眼含情，85mm人像电影质感" },
  { id: 28, category: "AI短剧", title: "民国谍战雨夜石库门", mode: "t2i", aspect: "9:16", draftPrompt: "竖幅民国悬疑短剧剧照，1937年上海雨夜昏黄路灯下的石库门弄堂，穿深色长风衣戴礼帽的男子在砖墙转角点烟警惕张望，地面水洼倒影，电影胶片感" },
  { id: 29, category: "AI短剧", title: "豪门晚宴水晶吊灯空镜", mode: "t2i", aspect: "9:16", draftPrompt: "竖幅现代短剧空场景参考图，奢华五星级酒店宴会厅，巨型金色水晶吊灯、香槟塔、大理石地面与丝绒长桌，暖金色高级灯光，画面空无一人" },
  { id: 30, category: "AI短剧", title: "城中村烟火气窄巷空镜", mode: "t2i", aspect: "9:16", draftPrompt: "竖幅现实主义短剧空场景参考图，南方老城中村狭窄街道，两侧瓷砖握手楼、防盗窗、空调外机、缠绕电线、路边亮灯小便利店，午后斜阳，写实摄影，画面无人物" },
  { id: 31, category: "AI短剧", title: "校园青春天台日落", mode: "t2i", aspect: "9:16", draftPrompt: "竖幅青春校园短剧剧照，高中教学楼铁丝网天台，穿蓝白校服的少年少女并肩靠在栏杆上喝汽水，金色夕阳把云层染成橘红色，青春胶片光晕" },
  { id: 32, category: "AI短剧", title: "古装大殿权谋对峙", mode: "t2i", aspect: "9:16", draftPrompt: "竖幅古装权谋短剧剧照，巍峨庄严的古代朝堂大殿，高耸朱红柱子间香烟袅袅，一道晨光斜穿大殿落在青铜香炉与玉阶上，电影级宏大氛围" },
  { id: 33, category: "AI短剧", title: "悬疑刑侦档案室深夜", mode: "t2i", aspect: "9:16", draftPrompt: "竖幅现代悬疑短剧场景，深夜警局刑侦白板墙，贴满人物关系照片、红线连线与地图标记，台灯冷白光打在凌乱卷宗桌上，紧张悬疑氛围" },
  { id: 34, category: "AI短剧", title: "治愈系乡村木屋小院", mode: "t2i", aspect: "9:16", draftPrompt: "竖幅治愈田园短剧场景，云南大理阳光温暖的夯土小院，葡萄架下摆着木桌茶具与新鲜橘子，远方是苍山白云，清新电影写实风格" },

  // ==================== 5. 建筑与室内设计 (35-42) ====================
  { id: 35, category: "建筑", title: "扎哈流线型海滨美术馆", mode: "t2i", aspect: "16:9", draftPrompt: "世界顶级建筑摄影，扎哈·哈迪德风格白色流体曲线海滨现代美术馆，大面积曲面玻璃幕墙反射落日海面与金色晚霞，广角移轴镜头，建筑杂志封面水准" },
  { id: 36, category: "建筑", title: "安藤忠雄清水混凝土光之教堂", mode: "t2i", aspect: "4:3", draftPrompt: "大师级建筑室内摄影，极简清水混凝土静谧空间，一面墙体镂空形成巨大的十字光束，自然阳光斜射在粗糙水泥墙面与木质长椅上，庄严禅意" },
  { id: 37, category: "建筑", title: "侘寂风极简微水泥客厅", mode: "t2i", aspect: "16:9", draftPrompt: "AD安邸杂志室内设计摄影，高级侘寂风客厅，暖灰色微水泥墙面、低矮亚麻布艺沙发、天然原木茶几、巨大落地窗外是摇曳竹影，柔和午后光影" },
  { id: 38, category: "建筑", title: "未来垂直森林生态摩天楼", mode: "t2i", aspect: "3:4", draftPrompt: "未来主义生态建筑效果图，新加坡风格的超高层垂直森林摩天大楼，每层错落露台种满热带乔木与空中瀑布，晴朗蓝天与玻璃幕墙反光，写实渲染" },
  { id: 39, category: "建筑", title: "江南苏州园林雪景亭台", mode: "t2i", aspect: "16:9", draftPrompt: "中国古典建筑摄影，冬日落雪的苏州拙政园，黛瓦白墙、飞檐六角亭、曲折廊桥与冰面残荷，红梅点缀雪中，清雅诗意构图" },
  { id: 40, category: "建筑", title: "挪威峡湾极光玻璃木屋", mode: "t2i", aspect: "16:9", draftPrompt: "北欧建筑摄影，建在雪山崖边的现代黑木与全景落地玻璃小屋，室内透出温暖橘黄壁炉灯光，夜空上方是绚丽舞动的绿色北极光" },
  { id: 41, category: "建筑", title: "宋代极简美学庭院茶室", mode: "t2i", aspect: "4:3", draftPrompt: "东方新中式室内设计摄影，宋代美学木构茶室，格栅落地门打开面对枯山水庭院与锦鲤池，案头青瓷茶器与一枝松针插花，宁静空灵" },
  { id: 42, category: "建筑", title: "复古工业风Loft书店", mode: "t2i", aspect: "16:9", draftPrompt: "商业空间室内摄影，旧发电厂改造的挑高两层工业风独立书店，红砖墙、黑色钢结构书架直抵天花板、旋转铁艺楼梯与暖光吊灯" },

  // ==================== 6. 自然风光与摄影 (43-50) ====================
  { id: 43, category: "风景", title: "冰岛钻石黑沙滩极光", mode: "t2i", aspect: "16:9", draftPrompt: "国家地理风光摄影大奖，冰岛黑沙滩上散落着晶莹剔透的蓝色碎冰，海浪拉丝长曝光，夜空中绿色与紫色极光如丝绸般横跨银河" },
  { id: 44, category: "风景", title: "川西贡嘎雪山日照金山", mode: "t2i", aspect: "16:9", draftPrompt: "史诗级风光摄影，清晨第一缕金红阳光洒在川西贡嘎雪山主峰之巅形成日照金山，山脚是翻涌的乳白色云海与高山冷杉林，哈苏中画幅清晰度" },
  { id: 45, category: "风景", title: "纳米布红沙漠银河星空", mode: "t2i", aspect: "16:9", draftPrompt: "天文风光摄影，纳米比亚红色沙丘优美的S形沙脊线条，一棵千年枯树剪影屹立其间，头顶是清晰璀璨的夏季银河核心与繁星" },
  { id: 46, category: "风景", title: "热带雨林瀑布丁达尔光", mode: "t2i", aspect: "3:4", draftPrompt: "自然生态风光摄影，茂密古老的原始雨林深处，数道金色耶稣光穿透树冠薄雾照在苔藓巨石与丝绸般流淌的清澈溪流瀑布上" },
  { id: 47, category: "风景", title: "深海珊瑚礁阳光透射", mode: "t2i", aspect: "16:9", draftPrompt: "水下自然摄影，马尔代夫清澈湛蓝海底，五彩斑斓的珊瑚礁与成群发光热带鱼游弋，海面透射下无数道晃动的光柱，一只海龟优雅滑行" },
  { id: 48, category: "风景", title: "京都岚山秋日红叶古道", mode: "t2i", aspect: "4:3", draftPrompt: "秋季人文风光摄影，日本京都雨后清晨，火红与金黄的枫叶铺满青苔石阶古道，尽头是隐约可见的朱红木门与石灯笼，空气湿润清透" },
  { id: 49, category: "风景", title: "航拍冰岛辫状河流大地肌理", mode: "t2i", aspect: "1:1", draftPrompt: "无人机90度垂直俯拍自然抽象摄影，冰岛高地黑色火山沙地上，冰川融水冲刷出金色、松石绿与乳白色交织的树枝状辫状河流，如同大地油画" },
  { id: 50, category: "风景", title: "超级单体雷暴与麦田", mode: "t2i", aspect: "16:9", draftPrompt: "极端天气风光摄影，美国大平原金黄色麦田上方，巨大的旋转超级单体雷暴云压境，云底泛着诡异蓝绿色，一道耀眼紫色闪电劈向地平线" },

  // ==================== 7. 梦幻与超现实 (51-58) ====================
  { id: 51, category: "梦幻", title: "云端发光巨鲸与天空之城", mode: "t2i", aspect: "16:9", draftPrompt: "史诗梦幻超现实插画，一头半透明散发星尘微光的巨大座头鲸优雅游过粉色晚霞云海，鲸鱼背上驮着灯火点点的童话城堡与风车，电影级浪漫幻想" },
  { id: 52, category: "梦幻", title: "发光水母玻璃植物温室", mode: "t2i", aspect: "3:4", draftPrompt: "奇幻唯美摄影，维多利亚式复古玻璃花房夜晚，无数散发柔和蓝紫色生物荧光的透明水母在热带蕨类植物与花丛间漂浮游动，梦幻仙境" },
  { id: 53, category: "梦幻", title: "埃舍尔风格无限星空图书馆", mode: "t2i", aspect: "3:4", draftPrompt: "超现实奇幻空间，无限向上下延伸的巴洛克式圆形巨型图书馆，旋转木梯交错悬浮，穹顶直接敞开连接璀璨星云，发光书页如飞鸟般在空中盘旋" },
  { id: 54, category: "梦幻", title: "镜面盐湖与水晶蝴蝶", mode: "t2i", aspect: "16:9", draftPrompt: "超现实唯美艺术，天空之镜乌尤尼盐湖在粉蓝暮色中倒映漫天星辰，成百上千只折射彩虹光芒的透明水晶蝴蝶从水面翩然起飞" },
  { id: 55, category: "微缩手工", title: "立体纸雕灯箱森林鹿群", mode: "t2i", aspect: "1:1", draftPrompt: "多层立体纸雕艺术灯箱摄影，精致镂空白色与暖米色卡纸层叠出森林、松树、小溪与奔跑的鹿群，内部隐藏暖金色背光透出丰富层次阴影，手工纸张纤维清晰" },
  { id: 56, category: "微缩手工", title: "乐高积木微缩赛博拉面街", mode: "t2i", aspect: "16:9", draftPrompt: "超写实微距摄影，全部由乐高塑料积木拼搭而成的微型东京深夜赛博拉面街，带透明发光霓虹件、乐高小人厨师与湿滑反光颗粒地板，移轴浅景深" },
  { id: 57, category: "科普图解", title: "复古机械相机爆炸剖面图", mode: "t2i", aspect: "4:3", draftPrompt: "工业设计精密爆炸分解剖面图，一台经典徕卡复古胶片相机的黄铜齿轮、玻璃光学镜片组、快门叶片与皮革机身按轴线悬浮展开，柔和工作室灰白背景，技术图鉴美学" },
  { id: 58, category: "UI与电商", title: "高端户外机能风电商平拍", mode: "t2i", aspect: "3:4", draftPrompt: "顶级时尚电商Lookbook俯拍平铺图（Flat-lay），浅灰水泥背景上整齐摆放卡其色冲锋衣、黑色工装裤、复古钛框眼镜、越野跑鞋与户外水壶，极简高级影棚柔光" },

  // ==================== 8. 商业产品、美食与潮玩 (59-64) ====================
  { id: 59, category: "商业产品", title: "奢华香水玻璃焦散广告", mode: "t2i", aspect: "1:1", draftPrompt: "国际一线奢侈品商业广告摄影，极简菱形切割透明玻璃香水瓶，镀金瓶盖，瓶身清晰烫金英文标签 'LUMIERE'，置于湿润黑色火山岩上，阳光穿透琥珀色香水投射绚丽焦散光影" },
  { id: 60, category: "商业产品", title: "瑞士陀飞轮机械腕表微距", mode: "t2i", aspect: "1:1", draftPrompt: "顶级奢华腕表商业微距摄影，镂空玫瑰金陀飞轮机械表盘，清晰可见蓝钢螺丝、红宝石轴承与精密拉丝齿轮，深邃黑色天鹅绒背景，戏剧性轮廓光" },
  { id: 61, category: "商业美食", title: "黑松露温泉蛋拉面特写", mode: "t2i", aspect: "4:3", draftPrompt: "米其林级美食商业摄影，手工粗陶碗盛着浓郁金黄鸡白汤拉面，切片黑松露、流心溏心蛋、炙烤叉烧与翠绿葱花，热气腾腾升起，暗调高级木桌布光" },
  { id: 62, category: "人文萌宠", title: "金色逆光草原奔跑金毛犬", mode: "t2i", aspect: "3:2", draftPrompt: "高端宠物写实摄影，一只毛发蓬松闪耀的金色寻回犬在傍晚逆光草原上欢快奔跑，耳朵飞扬、眼神清澈，长焦200mm奶油般虚化背景与暖金轮廓光" },
  { id: 63, category: "商业汽车", title: "新能源超跑雨夜城市海报", mode: "t2i", aspect: "16:9", draftPrompt: "汽车官方商业大片摄影，流线型液态银色未来电动超跑疾驰在雨夜都市高架桥上，车轮溅起水花，贯穿式红色LED尾灯与摩天楼灯光在湿滑路面拉出炫目倒影" },
  { id: 64, category: "潮玩3D", title: "泡泡玛特风格宇航员小柴犬盲盒", mode: "t2i", aspect: "1:1", draftPrompt: "潮流盲盒3D渲染，Q版可爱柴犬穿着磨砂白色与薄荷绿宇航服，戴透明球形头盔抱着发光小星星，柔和影棚三点布光，细腻PVC磨砂与植绒质感，C4D Redshift" },

  // ==================== 9. 文字海报、UI、国风与艺术 (65-70) ====================
  { id: 65, category: "文字海报", title: "中英双语深夜咖啡馆招牌", mode: "t2i", aspect: "1:1", draftPrompt: "写实街头夜景摄影，温馨现代精品咖啡馆门头，温暖霓虹灯牌清晰写着 '星夜咖啡 STARRY COFFEE'，木质黑板立牌清晰写着 '手冲咖啡 ¥32'，玻璃窗内暖光咖啡师忙碌" },
  { id: 66, category: "UI与电商", title: "深色玻璃拟态音乐App界面", mode: "t2i", aspect: "9:16", draftPrompt: "顶级苹果设计奖风格移动App UI界面展示图，深邃磨砂黑玻璃拟态音乐播放器界面，中央展示黑胶唱片封面与音频波形，清晰文字 'MIDNIGHT JAZZ' 与播放控制按钮，极简现代排版" },
  { id: 67, category: "国风艺术", title: "宋代工笔水墨金箔丹顶鹤", mode: "t2i", aspect: "3:4", draftPrompt: "中国传统工笔重彩国画，宣纸纹理与洒金箔背景，两只优雅丹顶鹤立于苍劲古松枝头，远山云雾淡墨晕染，右下角一方精致朱红篆刻印章，博物馆藏品级" },
  { id: 68, category: "国风艺术", title: "敦煌莫高窟飞天壁画", mode: "t2i", aspect: "3:4", draftPrompt: "敦煌莫高窟盛唐壁画艺术，石青、石绿、朱砂与斑驳贴金矿物颜料质感，衣袂飘飘的反弹琵琶飞天仙女在祥云莲花间起舞，历史沧桑裂纹与恢弘华美" },
  { id: 69, category: "国风艺术", title: "赛博国潮霓虹醒狮", mode: "t2i", aspect: "1:1", draftPrompt: "国潮赛博朋克艺术插画，传统岭南红金绒毛醒狮融合发光光纤胡须与精密机械关节，跃起在雨夜赛博牌坊之上，烟花与全息灯笼漫天飞舞" },
  { id: 70, category: "经典艺术", title: "莫奈印象派油画日出睡莲", mode: "t2i", aspect: "16:9", draftPrompt: "克劳德·莫奈印象派油画原作质感，厚涂油彩笔触与画布肌理，晨曦粉紫与嫩绿光影下的吉维尼花园睡莲池与日本木桥，色彩斑斓柔和" },

  // ==================== 10. 图像编辑：单图 & 双图合成 (71-100) ====================
  // 71-75: 换装 / 重打光 / 保持人物一致性（引用 #25 现代女主, #26 现代男主, #27 古装女主）
  { id: 71, category: "编辑-换装", title: "现代女主换黑色晚礼服+雨夜车窗", mode: "edit", aspect: "9:16", refTaskIds: [25], draftPrompt: "保持 <image1> 中女性的五官、长相和发型完全一致，将她的服装换成优雅的黑色丝绒露肩晚礼服配珍珠项链，场景改为雨夜豪车后座车窗旁，冷蓝色城市霓虹光影映在侧脸" },
  { id: 72, category: "编辑-换装", title: "现代女主换运动装在清晨海滨跑步", mode: "edit", aspect: "9:16", refTaskIds: [25], draftPrompt: "保持 <image1> 人物脸部特征100%不变，扎起高马尾，换成浅灰色修身瑜伽运动外套，在清晨阳光明媚的海滨木栈道上慢跑回眸微笑，自然运动写实摄影" },
  { id: 73, category: "编辑-换装", title: "现代男主换复古皮夹克+咖啡馆", mode: "edit", aspect: "9:16", refTaskIds: [26], draftPrompt: "严格保持 <image1> 男性的长相与神态不变，将西装换成棕色复古做旧皮夹克与黑色高领毛衣，坐在温暖的复古咖啡馆木桌旁端起手冲咖啡，电影胶片感" },
  { id: 74, category: "编辑-重打光", title: "古装女主切换为元宵灯会暖光夜景", mode: "edit", aspect: "9:16", refTaskIds: [27], draftPrompt: "保持 <image1> 古装女子的长相、红衣大氅与发饰完全一致，将雪景白天改为繁华的长安元宵花灯夜市，身后挂满温暖明亮的宫灯与流动人群虚化，暖金灯火照亮脸庞" },
  { id: 75, category: "编辑-换装", title: "古装女主换月白道袍御剑竹林", mode: "edit", aspect: "9:16", refTaskIds: [27], draftPrompt: "保持 <image1> 女子的五官与神态完全一致，将红色大氅换成飘逸清冷的月白色刺绣仙侠长袍，手持长剑站在晨雾竹林石阶上，仙气缭绕" },

  // 76-80: 场景季节/昼夜/天气变换（引用 #35 建筑, #37 客厅, #39 园林, #44 雪山, #48 京都）
  { id: 76, category: "编辑-时空", title: "海滨美术馆变为暴雪蓝调夜景", mode: "edit", aspect: "16:9", refTaskIds: [35], draftPrompt: "保留 <image1> 中白色流线型美术馆的完整建筑结构与构图视角，将落日晴天改为静谧的冬日大雪蓝调夜晚，建筑内部透出温暖金色灯光，屋顶和地面覆满积雪" },
  { id: 77, category: "编辑-时空", title: "侘寂客厅改为温馨圣诞壁炉夜", mode: "edit", aspect: "16:9", refTaskIds: [37], draftPrompt: "保持 <image1> 客厅的墙面、沙发、茶几和落地窗布局完全不变，将白天改为温暖夜晚，角落添置一棵亮着暖白彩灯的精致圣诞树，茶几摆上热红酒与香薰蜡烛" },
  { id: 78, category: "编辑-时空", title: "苏州雪景园林变为春日桃花细雨", mode: "edit", aspect: "16:9", refTaskIds: [39], draftPrompt: "保留 <image1> 苏州园林亭台廊桥与白墙黛瓦的完全一致构图，融化所有白雪，改为江南烟雨三月，岸边垂柳吐绿、盛开粉红桃花，水面泛起细雨涟漪" },
  { id: 79, category: "编辑-时空", title: "川西日照金山变为璀璨银河夜空", mode: "edit", aspect: "16:9", refTaskIds: [44], draftPrompt: "保留 <image1> 雪山山峰轮廓与云海构图完全不变，将日出金色天光改为深邃午夜星空，璀璨银河拱桥横跨雪山之巅，月光将云海映成幽蓝色" },
  { id: 80, category: "编辑-时空", title: "京都红叶古道改为樱花满开春季", mode: "edit", aspect: "4:3", refTaskIds: [48], draftPrompt: "保留 <image1> 石阶古道、木门和石灯笼的构图不变，将所有红色枫叶替换为盛开的浅粉色染井吉野樱花，微风吹落漫天樱花瓣铺满石阶" },

  // 81-86: 风格迁移（真人↔动漫↔黏土↔水墨↔像素↔油画）
  { id: 81, category: "编辑-风格", title: "现代女主转为新海诚二次元动画", mode: "edit", aspect: "9:16", refTaskIds: [25], draftPrompt: "保留 <image1> 人物的姿势、发型、米白风衣与窗边构图，将整张写实照片转化为顶级新海诚日系动画电影赛璐璐风格，通透光影与精致动漫五官" },
  { id: 82, category: "编辑-风格", title: "王家卫电影剧照转为3D黏土定格动画", mode: "edit", aspect: "16:9", refTaskIds: [1], draftPrompt: "保留 <image1> 撑伞女子与香港霓虹雨夜街头的完整构图与色彩，将画面转化为手工定格黏土动画风格，精致的陶土指纹肌理与微缩场景灯光" },
  { id: 83, category: "编辑-风格", title: "吉卜力面包店转为超写实摄影", mode: "edit", aspect: "16:9", refTaskIds: [10], draftPrompt: "严格保留 <image1> 中山坡花藤木屋面包店、黑猫和蓝天白云的布局构图，将二维动画转化为极度真实的欧洲乡村实景摄影，真实木纹、花瓣与自然阳光" },
  { id: 84, category: "编辑-风格", title: "新能源超跑转为复古赛博漫画海报", mode: "edit", aspect: "16:9", refTaskIds: [63], draftPrompt: "保留 <image1> 中银色超跑的疾驰动态与高架桥构图，将其转化为美式与日系融合的高对比赛博朋克手绘漫画风格，网点阴影、凌厉速度线与荧光青红撞色" },
  { id: 85, category: "编辑-风格", title: "苏州园林转为宋代青绿山水国画", mode: "edit", aspect: "16:9", refTaskIds: [39], draftPrompt: "保留 <image1> 亭台廊桥与园林构图，将实景摄影转化为宋代绢本青绿山水工笔画，矿物石青石绿设色、细腻勾线与宣纸古韵" },
  { id: 86, category: "编辑-风格", title: "柴犬盲盒转为毛茸茸羊毛毡公仔", mode: "edit", aspect: "1:1", refTaskIds: [64], draftPrompt: "保持 <image1> 宇航员柴犬的造型与动作不变，将光滑PVC塑料材质替换为手工戳制的蓬松柔软羊毛毡材质，清晰可见每一根细密绒毛，微距温暖影棚光" },

  // 87-92: 局部精准替换与商业二创（引用 #59 香水, #61 拉面, #62 甜品, #63 超跑, #65 咖啡店, #42 书店）
  { id: 87, category: "编辑-局部", title: "香水广告背景换为冰川蓝冰", mode: "edit", aspect: "1:1", refTaskIds: [59], draftPrompt: "严格保留 <image1> 中的香水瓶形状、金盖与瓶身 'LUMIERE' 字样100%不变，将底部黑色火山岩替换为晶莹剔透的冰岛冰川蓝冰与融水冰霜，清冷高级商业广告光" },
  { id: 88, category: "编辑-局部", title: "拉面碗旁增加抹茶与煎饺摆盘", mode: "edit", aspect: "4:3", refTaskIds: [61], draftPrompt: "保留 <image1> 中央的黑松露拉面碗主体完全不变，在木桌右侧自然增加一碟金黄酥脆的日式煎饺和一杯冒热气的抹茶，保持统一的暗调高级美食布光" },
  { id: 89, category: "编辑-局部", title: "金毛犬换为戴墨镜冲浪海滩场景", mode: "edit", aspect: "3:2", refTaskIds: [62], draftPrompt: "保持 <image1> 中金毛寻回犬的毛色、脸部神态和奔跑动态高度一致，为它戴上一副酷炫的复古玳瑁墨镜，将草原背景改为阳光明媚的夏威夷金色沙滩与蔚蓝海浪" },
  { id: 90, category: "编辑-局部", title: "电动超跑车漆改为哑光翡翠绿+沙漠公路", mode: "edit", aspect: "16:9", refTaskIds: [63], draftPrompt: "保留 <image1> 中未来电动超跑的车身造型与视角，将液态银色车漆改为高级哑光翡翠绿，场景从雨夜都市切换为夕阳金光下的红岩沙漠笔直公路，扬起细微沙尘" },
  { id: 91, category: "编辑-局部", title: "咖啡店门头招牌改为雪夜圣诞主题", mode: "edit", aspect: "1:1", refTaskIds: [65], draftPrompt: "保留 <image1> 咖啡馆门头架构与霓虹灯牌 '星夜咖啡 STARRY COFFEE' 文字清晰不变，门框挂上松枝圣诞花环与暖黄小串灯，天空飘落浪漫细雪" },
  { id: 92, category: "编辑-局部", title: "工业风书店添加在楼梯读书的女孩", mode: "edit", aspect: "16:9", refTaskIds: [42], draftPrompt: "保持 <image1> 工业风Loft书店的红砖墙、书架、旋转楼梯与灯光布局完全不变，在旋转楼梯中段自然加入一位穿米色毛衣低头安静看书的年轻女孩，光影融合自然" },

  // 93-100: 高难度双参考图合成（AI短剧人物+场景、商业人像+产品代言、双角色同框！）
  { id: 93, category: "编辑-双图合成", title: "AI短剧：现代女主置入豪门晚宴", mode: "edit", aspect: "9:16", refTaskIds: [29, 25], draftPrompt: "以 <image1> 的奢华水晶吊灯宴会厅为场景，将 <image2> 中的年轻女性自然置入画面中央，她手持一杯香槟微笑回眸，保持五官与米白气质风格一致，暖金色宴会厅灯光均匀打在身上" },
  { id: 94, category: "编辑-双图合成", title: "AI短剧：现代男主置入城中村窄巷", mode: "edit", aspect: "9:16", refTaskIds: [30, 26], draftPrompt: "以 <image1> 的城中村窄巷为实景，将 <image2> 中穿西装的英俊男子置入街道中景，他单手插袋神情沉稳地沿巷子走向镜头，午后斜阳在西装肩头留下自然高光与地面真实投影" },
  { id: 95, category: "编辑-双图合成", title: "AI短剧：男女主双人同框都市约会", mode: "edit", aspect: "9:16", refTaskIds: [25, 26], draftPrompt: "竖幅现代都市爱情短剧剧照，<image1> 的年轻女性与 <image2> 的西装男性并肩站在黄昏江边观景台，两人相视微笑，保持两人五官、发型和服装分别与原图高度一致，金色晚霞电影感" },
  { id: 96, category: "编辑-双图合成", title: "AI短剧：古装女主置入朝堂大殿", mode: "edit", aspect: "9:16", refTaskIds: [32, 27], draftPrompt: "以 <image1> 的巍峨古代朝堂大殿为背景，将 <image2> 中身穿正红大氅的古装女子置入玉阶中央，晨光斜束穿过香烟照亮她的身影，衣袂垂地，史诗权谋电影剧照" },
  { id: 97, category: "编辑-双图合成", title: "商业代言：现代女主手持LUMIERE香水", mode: "edit", aspect: "3:4", refTaskIds: [25, 59], draftPrompt: "高端美妆商业广告大片，<image1> 中的东亚女性优雅近景出镜，纤细手指轻托着 <image2> 中的 'LUMIERE' 玻璃香水瓶举在脸颊旁，人物五官与香水瓶外观文字100%还原，奢华影棚暖光" },
  { id: 98, category: "编辑-双图合成", title: "商业代言：现代男主佩戴陀飞轮腕表", mode: "edit", aspect: "3:4", refTaskIds: [26, 60], draftPrompt: "奢华男装杂志商业大片，<image1> 的西装男子抬手整理袖口，手腕上清晰佩戴着 <image2> 中的玫瑰金镂空陀飞轮机械腕表，人物五官与手表表盘细节精准保持，高级暗调打光" },
  { id: 99, category: "编辑-三图合成", title: "AI短剧三图合成：男女主同框大理小院", mode: "edit", aspect: "9:16", refTaskIds: [34, 25, 26], draftPrompt: "以 <image1> 的大理阳光木屋小院为场景，画面中 <image2> 的女性与 <image3> 的男性并肩坐在葡萄架下的木桌旁微笑品茶交谈，两人五官、发型和服装分别与各自参考图高度一致，斑驳树影与温暖午后自然光统一覆盖全身" },
  { id: 100, category: "编辑-双图合成", title: "梦幻联动：宇航员柴犬坐进未来超跑副驾", mode: "edit", aspect: "16:9", refTaskIds: [63, 64], draftPrompt: "创意商业海报，以 <image1> 的银色未来电动超跑打开鸥翼门停在雨夜都市街头为背景，<image2> 中可爱的宇航员小柴犬盲盒公仔神气地坐在超跑车头引擎盖上，车灯霓虹在它头盔玻璃上反射出绚丽光斑" },
];

const BASE_URL = process.env.STUDIO_URL ?? "http://127.0.0.1:8787";
const OUT_DIR = path.resolve("outputs", "bench100");
const RESULTS_FILE = path.join(OUT_DIR, "results.jsonl");

interface SavedResult {
  id: number;
  category: string;
  title: string;
  mode: "t2i" | "edit";
  aspect: string;
  draftPrompt: string;
  optimizedPrompt: string;
  negativePrompt: string;
  llmMs: number;
  llmOk: boolean;
  genWallMs: number;
  timings: Record<string, number>;
  filePath: string;
  url: string;
  status: "ok" | "error";
  error?: string;
}

function parseArg(name: string, fallback: number): number {
  const prefix = `--${name}=`;
  const hit = process.argv.find((a) => a.startsWith(prefix));
  if (!hit) return fallback;
  const n = Number(hit.slice(prefix.length));
  return Number.isFinite(n) ? n : fallback;
}

function loadExistingResults(): Map<number, SavedResult> {
  const map = new Map<number, SavedResult>();
  if (!fs.existsSync(RESULTS_FILE)) return map;
  const lines = fs.readFileSync(RESULTS_FILE, "utf8").split("\n");
  for (const line of lines) {
    const t = line.trim();
    if (!t) continue;
    try {
      const obj = JSON.parse(t) as SavedResult;
      if (obj.status === "ok" && obj.filePath && fs.existsSync(obj.filePath)) {
        map.set(obj.id, obj);
      }
    } catch {
      // ignore malformed line
    }
  }
  return map;
}

function fileToDataUrl(filePath: string): string {
  const buf = fs.readFileSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  const mime = ext === ".jpg" || ext === ".jpeg" ? "image/jpeg" : ext === ".webp" ? "image/webp" : "image/png";
  return `data:${mime};base64,${buf.toString("base64")}`;
}

async function optimizePrompt(task: BenchTask, refPaths: string[]): Promise<{ prompt: string; negative: string; ms: number; ok: boolean }> {
  const t0 = performance.now();
  try {
    const images = refPaths.map((p) => fileToDataUrl(p));
    const res = await fetch(`${BASE_URL}/api/optimize-prompt`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: task.draftPrompt,
        aspect: task.aspect,
        images: images.length > 0 ? images : undefined,
      }),
      signal: AbortSignal.timeout(120_000),
    });
    const ms = Math.round(performance.now() - t0);
    if (!res.ok) {
      return { prompt: task.draftPrompt, negative: "", ms, ok: false };
    }
    const data = (await res.json()) as { prompt?: string; negative_prompt?: string };
    return {
      prompt: data.prompt?.trim() || task.draftPrompt,
      negative: data.negative_prompt?.trim() || "",
      ms,
      ok: true,
    };
  } catch {
    return { prompt: task.draftPrompt, negative: "", ms: Math.round(performance.now() - t0), ok: false };
  }
}

async function runGeneration(
  task: BenchTask,
  prompt: string,
  refPaths: string[]
): Promise<{ url: string; filePath: string; wallMs: number; timings: Record<string, number> }> {
  const t0 = performance.now();
  let res: Response;
  if (task.mode === "edit" && refPaths.length > 0) {
    const fd = new FormData();
    fd.append("prompt", prompt);
    fd.append("size", task.aspect);
    fd.append("n", "1");
    fd.append("response_format", "url");
    // Distilled 4-step model best practice: keep CFG=1.0
    for (let i = 0; i < refPaths.length; i++) {
      const buf = fs.readFileSync(refPaths[i]);
      fd.append("image", new Blob([buf], { type: "image/png" }), path.basename(refPaths[i]));
    }
    res = await fetch(`${BASE_URL}/v1/images/edits`, {
      method: "POST",
      headers: { "X-Client-Source": "studio" },
      body: fd,
      signal: AbortSignal.timeout(240_000),
    });
  } else {
    res = await fetch(`${BASE_URL}/v1/images/generations`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Client-Source": "studio" },
      body: JSON.stringify({
        prompt,
        size: task.aspect,
        n: 1,
        response_format: "url",
      }),
      signal: AbortSignal.timeout(240_000),
    });
  }
  const wallMs = Math.round(performance.now() - t0);
  const body = (await res.json()) as any;
  if (!res.ok) {
    throw new Error(body?.error?.message || `HTTP ${res.status}`);
  }
  const url = String(body.data?.[0]?.url ?? "");
  const fileName = url.slice(url.lastIndexOf("/") + 1);
  const srcFile = path.resolve("outputs", "api", fileName);
  const safeName = `${String(task.id).padStart(3, "0")}_${task.category}_${task.title}.png`.replace(/[\\/:*?"<>|]/g, "_");
  const dstFile = path.join(OUT_DIR, safeName);
  if (fs.existsSync(srcFile)) {
    fs.copyFileSync(srcFile, dstFile);
  }
  return {
    url,
    filePath: fs.existsSync(dstFile) ? dstFile : srcFile,
    wallMs,
    timings: body.usage?.timings_ms ?? {},
  };
}

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const startId = parseArg("start", 1);
  const count = parseArg("count", TASKS.length);
  const skipExisting = !process.argv.includes("--force");

  const existing = loadExistingResults();
  const taskById = new Map(TASKS.map((t) => [t.id, t]));
  const slice = TASKS.filter((t) => t.id >= startId).slice(0, count);

  console.log(`[bench100] target=${BASE_URL}, tasks=${slice.length} (start=${startId}, existingOk=${existing.size})`);

  let okCount = 0;
  let errCount = 0;

  async function executeTask(task: BenchTask): Promise<SavedResult | null> {
    if (skipExisting && existing.has(task.id)) {
      return existing.get(task.id)!;
    }

    const refPaths: string[] = [];
    if (task.refTaskIds && task.refTaskIds.length > 0) {
      for (const rid of task.refTaskIds) {
        let refRes = existing.get(rid);
        if (!refRes || !fs.existsSync(refRes.filePath)) {
          const depTask = taskById.get(rid);
          if (depTask) {
            console.log(`  ↳ auto-generating dependency #${rid} (${depTask.title}) for #${task.id}...`);
            refRes = (await executeTask(depTask)) ?? undefined;
          }
        }
        if (refRes && fs.existsSync(refRes.filePath)) {
          refPaths.push(refRes.filePath);
        }
      }
      if (refPaths.length !== task.refTaskIds.length) {
        throw new Error(`Missing required reference images for #${task.id}: expected ${task.refTaskIds.length}, got ${refPaths.length}`);
      }
    }

    const opt = await optimizePrompt(task, refPaths);
    const gen = await runGeneration(task, opt.prompt, refPaths);
    const rec: SavedResult = {
      id: task.id,
      category: task.category,
      title: task.title,
      mode: task.mode,
      aspect: task.aspect,
      draftPrompt: task.draftPrompt,
      optimizedPrompt: opt.prompt,
      negativePrompt: opt.negative,
      llmMs: opt.ms,
      llmOk: opt.ok,
      genWallMs: gen.wallMs,
      timings: gen.timings,
      filePath: gen.filePath,
      url: gen.url,
      status: "ok",
    };
    fs.appendFileSync(RESULTS_FILE, JSON.stringify(rec) + "\n", "utf8");
    existing.set(task.id, rec);
    okCount++;
    const trS = ((gen.timings.transformerMs ?? 0) / 1000).toFixed(2);
    const totS = ((gen.timings.totalMs ?? gen.wallMs) / 1000).toFixed(2);
    console.log(
      `[${String(task.id).padStart(3, "0")}/100] OK | ${task.mode.toUpperCase()} ${task.aspect} | ${task.category} · ${task.title} | LLM=${opt.ms}ms(${opt.ok ? "ok" : "fb"}) | tr=${trS}s tot=${totS}s | ${path.basename(gen.filePath)}`
    );
    return rec;
  }

  for (const task of slice) {
    if (skipExisting && existing.has(task.id)) {
      okCount++;
      console.log(`[${String(task.id).padStart(3, "0")}/100] SKIP (cached) ${task.category} · ${task.title}`);
      continue;
    }
    try {
      await executeTask(task);
    } catch (err) {
      errCount++;
      const msg = err instanceof Error ? err.message : String(err);
      const rec: SavedResult = {
        id: task.id,
        category: task.category,
        title: task.title,
        mode: task.mode,
        aspect: task.aspect,
        draftPrompt: task.draftPrompt,
        optimizedPrompt: task.draftPrompt,
        negativePrompt: "",
        llmMs: 0,
        llmOk: false,
        genWallMs: 0,
        timings: {},
        filePath: "",
        url: "",
        status: "error",
        error: msg,
      };
      fs.appendFileSync(RESULTS_FILE, JSON.stringify(rec) + "\n", "utf8");
      console.error(`[${String(task.id).padStart(3, "0")}/100] FAIL | ${task.category} · ${task.title} | ${msg}`);
    }
  }

  console.log(`[bench100] FINISHED: ok=${okCount}, err=${errCount}, report=${RESULTS_FILE}`);
}

main().catch((e) => {
  console.error("[bench100] fatal:", e);
  process.exit(1);
});
