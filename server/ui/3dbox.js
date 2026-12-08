// Interactive Three.js 3D Box Stage & Free GLB/GLTF Scene Composer for ncnn-image-studio
// Supports: DeepSeek natural-language scene generation, TransformControls (W/E/R),
// drag-and-drop .glb/.gltf models (e.g. Poly Pizza / Poly Haven / local), and
// clean Shaded / Linear Depth / Wireframe PNG export for ControlNet & Reference Edit.

const THREE_CDN = "https://esm.sh/three@0.170.0";
const ORBIT_CDN = "https://esm.sh/three@0.170.0/examples/jsm/controls/OrbitControls.js";
const TRANSFORM_CDN = "https://esm.sh/three@0.170.0/examples/jsm/controls/TransformControls.js";
const GLTF_CDN = "https://esm.sh/three@0.170.0/examples/jsm/loaders/GLTFLoader.js";

const PRESET_SCENES = {
  xianxia_cliff: {
    title: "雪夜悬崖问剑",
    aspect: "16:9",
    suggested_prompt: "电影级宽银幕镜头，黄昏雪夜悬崖边，白衣剑客独立前景左侧，手握长剑，右侧远景是古松与飞檐孤亭，35mm低机位微仰拍，冷蓝暮光与暖色灯火对比，飘雪层次分明",
    notes: "35mm 低机位微仰拍，前景人物与远景古松形成强烈纵深",
    camera: { position: [0.4, 1.35, 5.4], target: [0.0, 1.15, -1.5], fov: 38 },
    lighting: { background: "#0d1526", key_color: "#ffd6a5", key_pos: [6, 8, 5], ambient_intensity: 0.45 },
    objects: [
      { id: "hero", label: "白衣剑客", type: "humanoid", position: [-1.0, 0, 0.4], rotation: [0, 22, 0], scale: [1, 1, 1], color: "#e2e8f0" },
      { id: "blade", label: "长剑", type: "sword", position: [-0.45, 0.95, 0.55], rotation: [12, 22, -32], scale: [1, 1, 1], color: "#38bdf8" },
      { id: "cliff_l", label: "前景崖石", type: "rock", position: [-2.6, 0, 1.2], rotation: [0, 35, 0], scale: [1.5, 0.9, 1.2], color: "#475569" },
      { id: "pine", label: "远景古松", type: "tree", position: [2.4, 0, -3.5], rotation: [0, -15, 0], scale: [1.3, 1.4, 1.3], color: "#10b981" },
      { id: "pavilion", label: "山崖古亭", type: "arch", position: [1.2, 0, -5.2], rotation: [0, -25, 0], scale: [1.2, 1.1, 1.2], color: "#f59e0b" },
    ],
  },
  cyber_street: {
    title: "赛博雨夜街头",
    aspect: "16:9",
    suggested_prompt: "赛博朋克雨夜霓虹街道，前景右侧停靠流线型科幻跑车，中景左侧穿风衣的行人背影面向深巷，两侧高耸霓虹建筑与灯柱形成强烈一点透视，湿润沥青倒影，28mm广角电影摄影",
    notes: "28mm 广角强化街道纵深，前景车辆与中景人物形成对角线平衡",
    camera: { position: [0.0, 1.5, 6.2], target: [0.0, 1.4, -4.0], fov: 48 },
    lighting: { background: "#090d1a", key_color: "#22d3ee", key_pos: [-5, 7, 4], ambient_intensity: 0.35 },
    objects: [
      { id: "walker", label: "风衣行人", type: "humanoid", position: [-1.1, 0, 0.6], rotation: [0, 165, 0], scale: [1, 1, 1], color: "#f472b6" },
      { id: "car", label: "科幻跑车", type: "vehicle", position: [1.6, 0, 1.1], rotation: [0, -162, 0], scale: [1.05, 1, 1.05], color: "#38bdf8" },
      { id: "bldg_l", label: "左侧霓虹楼", type: "box", position: [-4.2, 0, -3.0], rotation: [0, 0, 0], scale: [2.4, 6.0, 5.0], color: "#312e81" },
      { id: "bldg_r", label: "右侧霓虹楼", type: "box", position: [4.4, 0, -3.5], rotation: [0, 0, 0], scale: [2.6, 6.5, 5.5], color: "#1e3a8a" },
      { id: "gate", label: "远景天桥牌坊", type: "arch", position: [0, 0, -6.5], rotation: [0, 0, 0], scale: [2.4, 1.6, 1.0], color: "#ec4899" },
      { id: "lamp", label: "街灯柱", type: "pillar", position: [-2.4, 0, -0.5], rotation: [0, 0, 0], scale: [0.35, 3.6, 0.35], color: "#facc15" },
    ],
  },
  studio_duo: {
    title: "棚拍双人咖啡馆",
    aspect: "3:4",
    suggested_prompt: "85mm 浅景深人像摄影，暖午后咖啡馆窗边，两位年轻男女隔着圆桌对坐交谈，桌上放着陶瓷咖啡杯，左侧柔光窗户照亮面部轮廓，胶片质感自然肤色",
    notes: "85mm 中长焦压缩空间，人物与桌面关系紧凑自然",
    camera: { position: [0.3, 1.45, 4.8], target: [0.0, 1.1, 0.0], fov: 26 },
    lighting: { background: "#1c1917", key_color: "#fde68a", key_pos: [-5, 5, 4], ambient_intensity: 0.55 },
    objects: [
      { id: "p1", label: "左侧人物", type: "humanoid", position: [-0.85, 0, 0.0], rotation: [0, 55, 0], scale: [0.96, 0.96, 0.96], color: "#fb7185" },
      { id: "p2", label: "右侧人物", type: "humanoid", position: [0.85, 0, -0.15], rotation: [0, -60, 0], scale: [1.02, 1.02, 1.02], color: "#60a5fa" },
      { id: "tbl", label: "咖啡桌", type: "table", position: [0.0, 0, 0.05], rotation: [0, 0, 0], scale: [1.1, 0.9, 0.9], color: "#d97706" },
      { id: "plant", label: "背景绿植", type: "tree", position: [-1.8, 0, -2.0], rotation: [0, 20, 0], scale: [0.7, 0.75, 0.7], color: "#34d399" },
    ],
  },
  scifi_bridge: {
    title: "科幻舰桥舷窗",
    aspect: "16:9",
    suggested_prompt: "硬核科幻电影画面，太空飞船舰桥内部，宇航员背对镜头站在中央控制台前，透过前方巨大拱形观察窗俯瞰蓝色星球，冷蓝控制台微光与恒星轮廓光交织，35mm电影广角",
    notes: "对称式构图，前景控制台框定主体，远景巨球营造宏大尺度",
    camera: { position: [0.0, 1.65, 5.2], target: [0.0, 1.35, -3.0], fov: 40 },
    lighting: { background: "#050814", key_color: "#93c5fd", key_pos: [0, 6, -6], ambient_intensity: 0.35 },
    objects: [
      { id: "astro", label: "宇航员", type: "humanoid", position: [0.0, 0, 1.0], rotation: [0, 180, 0], scale: [1, 1, 1], color: "#f8fafc" },
      { id: "console", label: "中央控制台", type: "table", position: [0.0, 0, -0.3], rotation: [0, 0, 0], scale: [2.2, 1.0, 0.8], color: "#38bdf8" },
      { id: "frame", label: "舰桥舷窗框", type: "arch", position: [0.0, 0, -2.2], rotation: [0, 0, 0], scale: [2.6, 1.7, 0.8], color: "#64748b" },
      { id: "planet", label: "远景星球", type: "sphere", position: [0.8, 1.8, -8.5], rotation: [0, 0, 0], scale: [2.8, 2.8, 2.8], color: "#2563eb" },
    ],
  },
};

function degToRad(d) {
  return (Number(d) || 0) * (Math.PI / 180);
}

function buildPrimitiveGroup(THREE, type, colorHex) {
  const group = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(colorHex || "#60a5fa"),
    roughness: 0.55,
    metalness: 0.12,
  });

  const addMesh = (geo, x, y, z, rx = 0, ry = 0, rz = 0, customMat = mat) => {
    const m = new THREE.Mesh(geo, customMat);
    m.position.set(x, y, z);
    m.rotation.set(rx, ry, rz);
    m.castShadow = true;
    m.receiveShadow = true;
    group.add(m);
    return m;
  };

  switch (type) {
    case "humanoid": {
      // Bottom at y=0, total height ~1.75m, facing +z
      const darkMat = mat.clone();
      darkMat.color = mat.color.clone().multiplyScalar(0.72);
      addMesh(new THREE.BoxGeometry(0.16, 0.78, 0.18), -0.12, 0.39, 0, 0, 0, 0, darkMat); // left leg
      addMesh(new THREE.BoxGeometry(0.16, 0.78, 0.18), 0.12, 0.39, 0, 0, 0, 0, darkMat);  // right leg
      addMesh(new THREE.BoxGeometry(0.44, 0.58, 0.24), 0, 1.07, 0);                        // torso
      addMesh(new THREE.BoxGeometry(0.13, 0.56, 0.14), -0.31, 1.05, 0);                    // left arm
      addMesh(new THREE.BoxGeometry(0.13, 0.56, 0.14), 0.31, 1.05, 0);                     // right arm
      addMesh(new THREE.SphereGeometry(0.15, 16, 14), 0, 1.56, 0);                         // head
      // Subtle nose/facing indicator on +z
      addMesh(new THREE.ConeGeometry(0.05, 0.12, 8), 0, 1.55, 0.16, Math.PI / 2, 0, 0, darkMat);
      break;
    }
    case "pillar":
      addMesh(new THREE.CylinderGeometry(0.32, 0.36, 2.4, 16), 0, 1.2, 0);
      addMesh(new THREE.BoxGeometry(0.9, 0.18, 0.9), 0, 0.09, 0);
      addMesh(new THREE.BoxGeometry(0.9, 0.18, 0.9), 0, 2.31, 0);
      break;
    case "tree": {
      const trunkMat = new THREE.MeshStandardMaterial({ color: 0x785038, roughness: 0.85 });
      addMesh(new THREE.CylinderGeometry(0.14, 0.22, 1.2, 10), 0, 0.6, 0, 0, 0, 0, trunkMat);
      addMesh(new THREE.ConeGeometry(0.95, 1.4, 10), 0, 1.6, 0);
      addMesh(new THREE.ConeGeometry(0.7, 1.2, 10), 0, 2.35, 0);
      break;
    }
    case "arch":
      addMesh(new THREE.BoxGeometry(0.32, 2.4, 0.36), -1.0, 1.2, 0);
      addMesh(new THREE.BoxGeometry(0.32, 2.4, 0.36), 1.0, 1.2, 0);
      addMesh(new THREE.BoxGeometry(2.6, 0.34, 0.44), 0, 2.45, 0);
      break;
    case "table":
      addMesh(new THREE.BoxGeometry(1.4, 0.1, 0.9), 0, 0.78, 0);
      addMesh(new THREE.BoxGeometry(0.08, 0.74, 0.08), -0.6, 0.37, -0.35);
      addMesh(new THREE.BoxGeometry(0.08, 0.74, 0.08), 0.6, 0.37, -0.35);
      addMesh(new THREE.BoxGeometry(0.08, 0.74, 0.08), -0.6, 0.37, 0.35);
      addMesh(new THREE.BoxGeometry(0.08, 0.74, 0.08), 0.6, 0.37, 0.35);
      break;
    case "vehicle": {
      const wheelMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.7 });
      addMesh(new THREE.BoxGeometry(1.75, 0.52, 3.8), 0, 0.56, 0);
      addMesh(new THREE.BoxGeometry(1.5, 0.48, 1.9), 0, 1.04, -0.2);
      for (const [wx, wz] of [[-0.86, 1.15], [0.86, 1.15], [-0.86, -1.15], [0.86, -1.15]]) {
        addMesh(new THREE.CylinderGeometry(0.32, 0.32, 0.24, 16), wx, 0.32, wz, 0, 0, Math.PI / 2, wheelMat);
      }
      break;
    }
    case "rock":
      addMesh(new THREE.DodecahedronGeometry(0.85, 0), 0, 0.65, 0);
      break;
    case "sword": {
      const hiltMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.5 });
      addMesh(new THREE.BoxGeometry(0.05, 1.05, 0.02), 0, 0.75, 0);
      addMesh(new THREE.BoxGeometry(0.24, 0.05, 0.06), 0, 0.22, 0, 0, 0, 0, hiltMat);
      addMesh(new THREE.CylinderGeometry(0.025, 0.025, 0.22, 8), 0, 0.11, 0, 0, 0, 0, hiltMat);
      break;
    }
    case "sphere":
      addMesh(new THREE.SphereGeometry(0.6, 24, 18), 0, 0.6, 0);
      break;
    case "box":
    default:
      addMesh(new THREE.BoxGeometry(1.0, 1.0, 1.0), 0, 0.5, 0);
      break;
  }
  return group;
}

class Studio3DBoxEngine {
  constructor(mountEl, callbacks = {}) {
    this.mountEl = mountEl;
    this.callbacks = callbacks;
    this.THREE = null;
    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.orbit = null;
    this.transform = null;
    this.gltfLoader = null;
    this.grid = null;
    this.floor = null;
    this.keyLight = null;
    this.ambientLight = null;
    this.objects = []; // { id, label, type, color, group }
    this.selected = null;
    this.renderMode = "shaded"; // shaded | depth | wireframe
    this.aspect = "16:9";
    this.raycaster = null;
    this.pointer = null;
    this.depthMat = null;
    this.wireMat = null;
    this._raf = 0;
    this._ro = null;
    this._ready = false;
  }

  async init() {
    if (this._ready) return;
    const [THREE, orbitMod, transformMod, gltfMod] = await Promise.all([
      import(THREE_CDN),
      import(ORBIT_CDN),
      import(TRANSFORM_CDN),
      import(GLTF_CDN),
    ]);
    this.THREE = THREE;
    const { OrbitControls } = orbitMod;
    const { TransformControls } = transformMod;
    const { GLTFLoader } = gltfMod;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#0d1526");

    const w = Math.max(320, this.mountEl.clientWidth || 800);
    const h = Math.max(240, this.mountEl.clientHeight || 480);
    this.camera = new THREE.PerspectiveCamera(38, w / h, 0.2, 200);
    this.camera.position.set(0.4, 1.35, 5.4);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.shadowMap.enabled = true;
    this.renderer.domElement.style.display = "block";
    this.renderer.domElement.style.inlineSize = "100%";
    this.renderer.domElement.style.blockSize = "100%";
    this.mountEl.innerHTML = "";
    this.mountEl.appendChild(this.renderer.domElement);

    this.ambientLight = new THREE.AmbientLight(0xffffff, 0.5);
    this.scene.add(this.ambientLight);

    this.keyLight = new THREE.DirectionalLight(0xffd6a5, 1.35);
    this.keyLight.position.set(6, 8, 5);
    this.keyLight.castShadow = true;
    this.scene.add(this.keyLight);

    const fill = new THREE.DirectionalLight(0x7dd3fc, 0.45);
    fill.position.set(-6, 4, -4);
    this.scene.add(fill);

    this.grid = new THREE.GridHelper(20, 20, 0x334155, 0x1e293b);
    this.scene.add(this.grid);

    const floorGeo = new THREE.PlaneGeometry(30, 30);
    const floorMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.95, metalness: 0.0 });
    this.floor = new THREE.Mesh(floorGeo, floorMat);
    this.floor.rotation.x = -Math.PI / 2;
    this.floor.position.y = -0.002;
    this.floor.receiveShadow = true;
    this.scene.add(this.floor);

    this.orbit = new OrbitControls(this.camera, this.renderer.domElement);
    this.orbit.enableDamping = true;
    this.orbit.target.set(0, 1.15, -1.5);

    this.transform = new TransformControls(this.camera, this.renderer.domElement);
    this.transform.addEventListener("dragging-changed", (ev) => {
      this.orbit.enabled = !ev.value;
    });
    this.scene.add(this.transform.getHelper ? this.transform.getHelper() : this.transform);

    this.gltfLoader = new GLTFLoader();
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();

    // Linear depth material (white = near, black = far) for ControlNet Depth!
    this.depthMat = new THREE.ShaderMaterial({
      uniforms: {
        uNear: { value: 0.5 },
        uFar: { value: 16.0 },
      },
      vertexShader: `
        varying float vViewZ;
        void main() {
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          vViewZ = -mv.z;
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: `
        uniform float uNear;
        uniform float uFar;
        varying float vViewZ;
        void main() {
          float d = clamp(1.0 - (vViewZ - uNear) / max(0.001, uFar - uNear), 0.0, 1.0);
          gl_FragColor = vec4(vec3(d), 1.0);
        }
      `,
    });

    this.wireMat = new THREE.MeshBasicMaterial({ color: 0xe2e8f0, wireframe: true });

    // Click to select object
    this.renderer.domElement.addEventListener("pointerdown", (e) => this._onPointerDown(e));

    // Drag & drop .glb/.gltf directly onto 3D viewport
    this.mountEl.addEventListener("dragover", (e) => {
      e.preventDefault();
      this.mountEl.classList.add("drop-hover");
    });
    this.mountEl.addEventListener("dragleave", () => {
      this.mountEl.classList.remove("drop-hover");
    });
    this.mountEl.addEventListener("drop", async (e) => {
      e.preventDefault();
      this.mountEl.classList.remove("drop-hover");
      const file = e.dataTransfer?.files?.[0];
      if (file && /\.(glb|gltf)$/i.test(file.name)) {
        await this.loadGlbFile(file);
      }
    });

    // Keyboard shortcuts: W=translate, E=rotate, R=scale, Delete=remove selected
    window.addEventListener("keydown", (e) => {
      if (!this.mountEl.offsetParent) return;
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "w" || e.key === "W") this.setTransformMode("translate");
      else if (e.key === "e" || e.key === "E") this.setTransformMode("rotate");
      else if (e.key === "r" || e.key === "R") this.setTransformMode("scale");
      else if (e.key === "Delete" || e.key === "Backspace") this.removeSelected();
    });

    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(this.mountEl);

    this._ready = true;
    this.loadSceneGraph(PRESET_SCENES.xianxia_cliff);
    this._animate();
  }

  _animate() {
    this._raf = requestAnimationFrame(() => this._animate());
    if (!this.mountEl || !this.mountEl.offsetParent) return;
    if (this.orbit) this.orbit.update();
    if (this.renderer && this.scene && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }
  }

  _disposeGroup(group) {
    if (!group) return;
    group.traverse((node) => {
      if (node.geometry) node.geometry.dispose();
      if (node.material) {
        const mats = Array.isArray(node.material) ? node.material : [node.material];
        for (const m of mats) {
          if (m.map) m.map.dispose();
          if (m.normalMap) m.normalMap.dispose();
          if (m.roughnessMap) m.roughnessMap.dispose();
          if (m.metalnessMap) m.metalnessMap.dispose();
          if (m.emissiveMap) m.emissiveMap.dispose();
          m.dispose?.();
        }
      }
    });
  }

  _fitDepthRange() {
    if (!this.depthMat || this.objects.length === 0) return;
    const box = new this.THREE.Box3();
    for (const o of this.objects) box.expandByObject(o.group);
    const center = new this.THREE.Vector3();
    const size = new this.THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);
    const dist = this.camera.position.distanceTo(center);
    const radius = Math.max(2.0, size.length() * 0.65);
    this.depthMat.uniforms.uNear.value = Math.max(0.2, dist - radius);
    this.depthMat.uniforms.uFar.value = Math.max(4.0, dist + radius * 1.4);
  }

  resize() {
    if (!this.renderer || !this.camera) return;
    const w = Math.max(320, this.mountEl.clientWidth);
    const h = Math.max(240, this.mountEl.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  _onPointerDown(e) {
    if (e.button !== 0 || (this.transform && this.transform.dragging)) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const roots = this.objects.map((o) => o.group);
    const hits = this.raycaster.intersectObjects(roots, true);
    if (hits.length > 0) {
      let cur = hits[0].object;
      while (cur && !cur.userData?.studioObjId) cur = cur.parent;
      if (cur?.userData?.studioObjId) {
        this.selectById(cur.userData.studioObjId);
      }
    }
  }

  setTransformMode(mode) {
    if (this.transform) this.transform.setMode(mode);
    this.callbacks.onTransformMode?.(mode);
  }

  setFov(fov) {
    if (!this.camera) return;
    this.camera.fov = Math.min(75, Math.max(15, Number(fov) || 38));
    this.camera.updateProjectionMatrix();
  }

  setRenderMode(mode) {
    this.renderMode = mode;
    if (!this.scene) return;
    if (mode === "depth") {
      this._fitDepthRange();
      this.scene.overrideMaterial = this.depthMat;
      this.scene.background = new this.THREE.Color("#000000");
      if (this.grid) this.grid.visible = false;
    } else if (mode === "wireframe") {
      this.scene.overrideMaterial = this.wireMat;
      this.scene.background = new this.THREE.Color("#000000");
      if (this.grid) this.grid.visible = false;
    } else {
      this.scene.overrideMaterial = null;
      this.scene.background = new this.THREE.Color(this._bgHex || "#0d1526");
      if (this.grid) this.grid.visible = true;
    }
  }

  clearScene() {
    if (this.transform) this.transform.detach();
    for (const o of this.objects) {
      this.scene.remove(o.group);
      this._disposeGroup(o.group);
    }
    this.objects = [];
    this.selected = null;
    this._notifyObjects();
  }

  addPrimitive(type, label, opts = {}) {
    const id = opts.id || `obj_${Date.now()}_${Math.floor(Math.random() * 1000)}`;
    const color = opts.color || "#38bdf8";
    const group = buildPrimitiveGroup(this.THREE, type, color);
    group.userData.studioObjId = id;
    const pos = opts.position || [0, 0, 0];
    const rot = opts.rotation || [0, 0, 0];
    const scl = opts.scale || [1, 1, 1];
    group.position.set(pos[0], pos[1], pos[2]);
    group.rotation.set(degToRad(rot[0]), degToRad(rot[1]), degToRad(rot[2]));
    group.scale.set(scl[0], scl[1], scl[2]);
    this.scene.add(group);
    const entry = { id, label: label || type, type, color, group };
    this.objects.push(entry);
    this._notifyObjects();
    return entry;
  }

  async loadGlbFile(file) {
    const url = URL.createObjectURL(file);
    try {
      await this.loadGlbUrl(url, file.name.replace(/\.(glb|gltf)$/i, ""));
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  async loadGlbUrl(url, label = "3D模型") {
    return new Promise((resolve, reject) => {
      this.gltfLoader.load(
        url,
        (gltf) => {
          const root = new this.THREE.Group();
          const model = gltf.scene;
          // Auto-normalize scale to ~1.75m tall and place bottom on y=0
          const box = new this.THREE.Box3().setFromObject(model);
          const size = new this.THREE.Vector3();
          const center = new this.THREE.Vector3();
          box.getSize(size);
          box.getCenter(center);
          const maxDim = Math.max(size.x, size.y, size.z, 0.001);
          const s = 1.75 / maxDim;
          model.scale.setScalar(s);
          model.position.set(-center.x * s, -box.min.y * s, -center.z * s);
          root.add(model);

          const id = `glb_${Date.now()}`;
          root.userData.studioObjId = id;
          this.scene.add(root);
          const entry = { id, label, type: "glb", color: "#a78bfa", group: root };
          this.objects.push(entry);
          this.selectById(id);
          this._notifyObjects();
          resolve(entry);
        },
        undefined,
        (err) => reject(err)
      );
    });
  }

  selectById(id) {
    const found = this.objects.find((o) => o.id === id) || null;
    this.selected = found;
    if (this.transform) {
      if (found) this.transform.attach(found.group);
      else this.transform.detach();
    }
    this._notifyObjects();
  }

  removeSelected() {
    if (!this.selected) return;
    const id = this.selected.id;
    this.transform.detach();
    this.scene.remove(this.selected.group);
    this._disposeGroup(this.selected.group);
    this.objects = this.objects.filter((o) => o.id !== id);
    this.selected = null;
    this._notifyObjects();
  }

  loadSceneGraph(graph) {
    if (!this._ready || !graph) return;
    this.clearScene();
    this._bgHex = graph.lighting?.background || "#0d1526";
    if (this.renderMode === "shaded") {
      this.scene.background = new this.THREE.Color(this._bgHex);
    }
    if (graph.lighting) {
      this.keyLight.color.set(graph.lighting.key_color || "#ffd6a5");
      const kp = graph.lighting.key_pos || [6, 8, 5];
      this.keyLight.position.set(kp[0], kp[1], kp[2]);
      this.ambientLight.intensity = graph.lighting.ambient_intensity ?? 0.45;
    }
    if (graph.camera) {
      const cp = graph.camera.position || [0, 1.6, 5.5];
      const ct = graph.camera.target || [0, 1.1, 0];
      this.camera.position.set(cp[0], cp[1], cp[2]);
      this.orbit.target.set(ct[0], ct[1], ct[2]);
      this.setFov(graph.camera.fov || 38);
      this.orbit.update();
    }
    for (const o of graph.objects || []) {
      this.addPrimitive(o.type, o.label, o);
    }
    if (this.objects.length > 0) {
      this.selectById(this.objects[0].id);
    }
    this.callbacks.onSceneLoaded?.(graph);
  }

  exportPngDataUrl(mode = this.renderMode) {
    const prevMode = this.renderMode;
    const prevSel = this.selected;
    const prevGrid = this.grid ? this.grid.visible : true;
    const helper = this.transform?.getHelper ? this.transform.getHelper() : this.transform;
    const prevHelperVis = helper ? helper.visible : false;

    if (helper) helper.visible = false;
    if (this.transform) this.transform.detach();
    this.setRenderMode(mode);
    if (this.grid) this.grid.visible = false;

    // Auto-fit depth near/far to current scene bounds for crisp full-range ControlNet depth!
    if (mode === "depth" && this.objects.length > 0) {
      this._fitDepthRange();
    }

    this.renderer.render(this.scene, this.camera);
    const dataUrl = this.renderer.domElement.toDataURL("image/png");

    // Restore editor view
    this.setRenderMode(prevMode);
    if (this.grid) this.grid.visible = prevGrid;
    if (prevSel && this.transform) this.transform.attach(prevSel.group);
    if (helper) helper.visible = prevHelperVis;
    this.renderer.render(this.scene, this.camera);
    return dataUrl;
  }

  _notifyObjects() {
    this.callbacks.onObjectsChanged?.(this.objects, this.selected?.id || null);
  }
}

window.Studio3DBox = {
  PRESET_SCENES,
  create(mountEl, callbacks) {
    const eng = new Studio3DBoxEngine(mountEl, callbacks);
    return eng;
  },
};
