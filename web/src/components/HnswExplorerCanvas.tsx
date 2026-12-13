import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import {
  ALGORITHM_CONFIGS,
  ARXIV_CATEGORY_META,
  STEP_KIND_META,
  type AlgorithmId,
  type Dataset3D,
  type ExplorerMode,
  type FilterTraceResult,
  type GraphTopology,
  type HnswBuildStage,
  type RaceResult,
  type SearchTrace,
  type VamanaPruneDiff,
  type VoronoiCentroid,
} from '../types/contracts';
import { CLUSTER_CATALOG } from '../engine/fallbackData';
import {
  createSpring1D,
  createSpring3D,
  prefersReducedMotion,
  setSpring3DTarget,
  snapSpring3D,
  stepSpring1D,
  stepSpring3D,
} from '../utils/physics';
import { RotateCcw, Layers } from 'lucide-react';

interface HnswExplorerCanvasProps {
  mode: ExplorerMode;
  dataset: Dataset3D;
  topology: GraphTopology;
  trace: SearchTrace;
  algorithm: AlgorithmId;
  queryId: number | null;
  queryCoord: [number, number, number];
  currentStep: number;
  visibleLayers: boolean[];
  voronoiCentroids: VoronoiCentroid[];
  raceResult?: RaceResult | null;
  raceStep?: number;
  filterResult?: FilterTraceResult | null;
  buildLabKind?: 'vamana' | 'hnsw';
  vamanaPass?: 1 | 2;
  vamanaPruneDiff?: VamanaPruneDiff | null;
  hnswBuildStage?: HnswBuildStage | null;
  onSelectNode: (nodeId: number) => void;
  focusNodeTrigger?: { id: number; seq: number } | null;
}

interface InstanceRef {
  nodeId: number;
  layer: number;
}

interface HoveredNodeInfo {
  nodeId: number;
  label: string;
  clusterName: string;
  maxLayer: number;
  year?: number;
  category?: string;
  arxivId?: string;
  x: number;
  y: number;
}

interface DatasetScale {
  xzScale: number;
  yReliefScale: number;
}

const LAYER_SPACING = 2.15;
const CLUSTER_PALETTE = [
  '#22D3EE',
  '#38BDF8',
  '#34D399',
  '#818CF8',
  '#A78BFA',
  '#F472B6',
  '#2DD4BF',
  '#F59E0B',
  '#FB923C',
  '#4ADE80',
  '#FB7185',
  '#E879F9',
];

export function computeDatasetScale(dataset: Dataset3D): DatasetScale {
  let maxXZ = 1;
  let maxY = 1;
  for (const [x, y, z] of dataset.coords3d) {
    maxXZ = Math.max(maxXZ, Math.abs(x), Math.abs(z));
    maxY = Math.max(maxY, Math.abs(y));
  }
  return {
    xzScale: 5.5 / maxXZ,
    yReliefScale: 0.35 / maxY,
  };
}

export function getLayerY(layer: number, maxLayer: number): number {
  const effectiveMax = Math.max(1, maxLayer);
  return (layer - effectiveMax * 0.42) * LAYER_SPACING;
}

export function coordToWorld(
  coord: [number, number, number],
  maxLayer: number,
  scale: DatasetScale,
  layer: number
): THREE.Vector3 {
  const baseY = getLayerY(layer, maxLayer);
  return new THREE.Vector3(
    coord[0] * scale.xzScale,
    baseY + coord[1] * scale.yReliefScale,
    coord[2] * scale.xzScale
  );
}

export function getNodePosition(
  dataset: Dataset3D,
  topology: GraphTopology,
  scale: DatasetScale,
  nodeId: number,
  layer: number
): THREE.Vector3 {
  const c = dataset.coords3d[nodeId] ?? [0, 0, 0];
  return coordToWorld(c, topology.max_layer, scale, layer);
}

function getClusterColorHex(clusterId: number): number {
  const hexStr = CLUSTER_PALETTE[Math.abs(clusterId) % CLUSTER_PALETTE.length] ?? '#22D3EE';
  return new THREE.Color(hexStr).getHex();
}

function getClusterDisplayName(dataset: Dataset3D, clusterId: number): string {
  if (Array.isArray(dataset.cluster_names) && dataset.cluster_names[clusterId]) {
    return dataset.cluster_names[clusterId];
  }
  if (dataset.name.includes('fallback')) {
    return CLUSTER_CATALOG[clusterId % CLUSTER_CATALOG.length]?.name ?? `Cluster ${clusterId + 1}`;
  }
  return `Semantic Cluster #${clusterId + 1}`;
}

function disposeGroupChildren(group: THREE.Group): void {
  while (group.children.length > 0) {
    const child = group.children[0];
    group.remove(child);
    child.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.geometry) mesh.geometry.dispose();
      const mat = mesh.material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else if (mat) mat.dispose();
    });
  }
}

export const HnswExplorerCanvas: React.FC<HnswExplorerCanvasProps> = ({
  mode,
  dataset,
  topology,
  trace,
  algorithm,
  queryId,
  queryCoord,
  currentStep,
  visibleLayers,
  voronoiCentroids,
  raceResult,
  raceStep = 0,
  filterResult,
  buildLabKind = 'vamana',
  vamanaPass = 2,
  vamanaPruneDiff,
  hnswBuildStage,
  onSelectNode,
  focusNodeTrigger,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [webglSupported, setWebglSupported] = useState(true);
  const [hoveredInfo, setHoveredInfo] = useState<HoveredNodeInfo | null>(null);

  const scale = useMemo(() => computeDatasetScale(dataset), [dataset]);

  const maxRenderedNodes = useMemo(() => {
    const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4;
    if (cores <= 2) return 750;
    if (cores <= 4) return 1500;
    return 3000;
  }, []);

  const renderNodeIds = useMemo(() => {
    if (dataset.count <= maxRenderedNodes) {
      return Array.from({ length: dataset.count }, (_, i) => i);
    }
    const stride = dataset.count / maxRenderedNodes;
    const ids = new Set<number>();
    for (let i = 0; i < maxRenderedNodes; i++) {
      ids.add(Math.min(dataset.count - 1, Math.floor(i * stride)));
    }
    if (queryId !== null) ids.add(queryId);
    ids.add(trace.entry_node);
    for (const s of trace.steps) {
      ids.add(s.to_node);
      if (s.from_node !== null) ids.add(s.from_node);
    }
    for (const r of trace.results) ids.add(r.id);
    if (filterResult) {
      for (const b of filterResult.bridgeNodes) ids.add(b);
      for (const r of filterResult.trace.results) ids.add(r.id);
    }
    return Array.from(ids);
  }, [dataset.count, maxRenderedNodes, queryId, trace, filterResult]);

  const stateRef = useRef({
    dataset,
    topology,
    scale,
    onSelectNode,
  });
  stateRef.current = { dataset, topology, scale, onSelectNode };

  const cameraControlRef = useRef<{
    reset: () => void;
    focusNode: (nodeId: number, layer: number) => void;
    focusCoord: (coord: [number, number, number]) => void;
  } | null>(null);

  useEffect(() => {
    if (!focusNodeTrigger) return;
    cameraControlRef.current?.focusNode(focusNodeTrigger.id, 0);
  }, [focusNodeTrigger]);

  const sceneObjectsRef = useRef<{
    scene: THREE.Scene;
    instancedMesh: THREE.InstancedMesh | null;
    instanceRefs: InstanceRef[];
    staticGroup: THREE.Group;
    traversalGroup: THREE.Group;
    queryBeaconGroup: THREE.Group;
    activePulse: THREE.Mesh;
    pulseRing: THREE.Mesh;
    pulseTarget: THREE.Vector3;
    pulsePosSpring: ReturnType<typeof createSpring3D>;
    lastStepForPulse: number;
    racePulses: Record<'hnsw' | 'vamana' | 'ivf_pq', {
      mesh: THREE.Mesh;
      spring: ReturnType<typeof createSpring3D>;
      target: THREE.Vector3;
      active: boolean;
    }>;
  } | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        powerPreference: 'high-performance',
        alpha: false,
      });
    } catch {
      setWebglSupported(false);
      return;
    }

    const gl = renderer.getContext();
    if (!gl) {
      renderer.dispose();
      setWebglSupported(false);
      return;
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    renderer.setPixelRatio(dpr);
    renderer.setClearColor(0x07090e, 1);
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.touchAction = 'none';
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x07090e, 0.018);

    const camera = new THREE.PerspectiveCamera(
      46,
      Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
      0.1,
      160
    );

    const ambient = new THREE.AmbientLight(0xdbeafe, 0.94);
    scene.add(ambient);
    const keyLight = new THREE.DirectionalLight(0x22d3ee, 1.3);
    keyLight.position.set(10, 16, 12);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0xa78bfa, 0.72);
    rimLight.position.set(-12, -8, -10);
    scene.add(rimLight);

    const staticGroup = new THREE.Group();
    scene.add(staticGroup);

    const traversalGroup = new THREE.Group();
    scene.add(traversalGroup);

    // Query Star / Beacon
    const queryBeaconGroup = new THREE.Group();
    const starCore = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.24, 0),
      new THREE.MeshBasicMaterial({ color: 0xf8fafc })
    );
    const starHalo = new THREE.Mesh(
      new THREE.RingGeometry(0.32, 0.39, 32),
      new THREE.MeshBasicMaterial({
        color: 0x22d3ee,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.85,
      })
    );
    starHalo.rotation.x = Math.PI / 2;
    queryBeaconGroup.add(starCore);
    queryBeaconGroup.add(starHalo);
    scene.add(queryBeaconGroup);

    const activePulse = new THREE.Mesh(
      new THREE.SphereGeometry(0.18, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0x22d3ee })
    );
    scene.add(activePulse);

    const pulseRing = new THREE.Mesh(
      new THREE.RingGeometry(0.25, 0.34, 32),
      new THREE.MeshBasicMaterial({
        color: 0x22d3ee,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.9,
      })
    );
    scene.add(pulseRing);

    const makeRacePulse = (hex: number) => {
      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.17, 14, 14),
        new THREE.MeshBasicMaterial({ color: hex })
      );
      mesh.visible = false;
      scene.add(mesh);
      return {
        mesh,
        spring: createSpring3D(0, 0, 0),
        target: new THREE.Vector3(0, 0, 0),
        active: false,
      };
    };

    const racePulses = {
      hnsw: makeRacePulse(ALGORITHM_CONFIGS.hnsw.accentHex),
      vamana: makeRacePulse(ALGORITHM_CONFIGS.vamana.accentHex),
      ivf_pq: makeRacePulse(ALGORITHM_CONFIGS.ivf_pq.accentHex),
    };

    sceneObjectsRef.current = {
      scene,
      instancedMesh: null,
      instanceRefs: [],
      staticGroup,
      traversalGroup,
      queryBeaconGroup,
      activePulse,
      pulseRing,
      pulseTarget: new THREE.Vector3(0, 0, 0),
      pulsePosSpring: createSpring3D(0, 0, 0),
      lastStepForPulse: -1,
      racePulses,
    };

    const defaultTheta = 0.62;
    const defaultPhi = 1.06;
    const defaultRadius = 15.8;

    const thetaSpring = createSpring1D(defaultTheta);
    const phiSpring = createSpring1D(defaultPhi);
    const radiusSpring = createSpring1D(defaultRadius);
    const targetSpring = createSpring3D(0, 0.25, 0);
    const parallaxX = createSpring1D(0);
    const parallaxY = createSpring1D(0);

    let orbitVelTheta = 0;
    let orbitVelPhi = 0;
    let isDragging = false;
    let pointerDownPos = { x: 0, y: 0 };
    let lastPointerPos = { x: 0, y: 0 };
    let pinchStartDist: number | null = null;
    let pinchStartRadius = defaultRadius;
    const activePointers = new Map<number, { x: number; y: number }>();

    cameraControlRef.current = {
      reset: () => {
        thetaSpring.target = defaultTheta;
        phiSpring.target = defaultPhi;
        radiusSpring.target = defaultRadius;
        setSpring3DTarget(targetSpring, 0, 0.25, 0);
        orbitVelTheta = 0;
        orbitVelPhi = 0;
      },
      focusNode: (nodeId: number, layer: number) => {
        const { dataset: ds, topology: topo, scale: sc } = stateRef.current;
        const pos = getNodePosition(ds, topo, sc, nodeId, layer);
        setSpring3DTarget(targetSpring, pos.x * 0.45, pos.y * 0.55, pos.z * 0.45);
        radiusSpring.target = Math.max(8.5, Math.min(radiusSpring.target, 12.2));
      },
      focusCoord: (coord: [number, number, number]) => {
        const { topology: topo, scale: sc } = stateRef.current;
        const pos = coordToWorld(coord, topo.max_layer, sc, 0);
        setSpring3DTarget(targetSpring, pos.x * 0.42, pos.y * 0.45, pos.z * 0.42);
      },
    };

    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();

    const hitTestNode = (clientX: number, clientY: number): InstanceRef | null => {
      const objs = sceneObjectsRef.current;
      if (!objs || !objs.instancedMesh) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObject(objs.instancedMesh, false);
      if (hits.length > 0 && hits[0].instanceId !== undefined) {
        return objs.instanceRefs[hits[0].instanceId] ?? null;
      }
      return null;
    };

    const onPointerDown = (e: PointerEvent) => {
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (activePointers.size === 1) {
        isDragging = true;
        pointerDownPos = { x: e.clientX, y: e.clientY };
        lastPointerPos = { x: e.clientX, y: e.clientY };
        orbitVelTheta = 0;
        orbitVelPhi = 0;
      } else if (activePointers.size === 2) {
        isDragging = false;
        const pts = Array.from(activePointers.values());
        pinchStartDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        pinchStartRadius = radiusSpring.target;
      }
      renderer.domElement.setPointerCapture?.(e.pointerId);
    };

    const onPointerMove = (e: PointerEvent) => {
      if (activePointers.has(e.pointerId)) {
        activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      }

      if (activePointers.size === 2 && pinchStartDist !== null) {
        const pts = Array.from(activePointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (dist > 10) {
          const scaleFactor = pinchStartDist / dist;
          radiusSpring.target = Math.max(5.5, Math.min(30, pinchStartRadius * scaleFactor));
        }
        return;
      }

      const rect = renderer.domElement.getBoundingClientRect();
      if (isDragging) {
        const dx = e.clientX - lastPointerPos.x;
        const dy = e.clientY - lastPointerPos.y;
        lastPointerPos = { x: e.clientX, y: e.clientY };

        const dTheta = -dx * 0.0065;
        const dPhi = -dy * 0.0055;
        thetaSpring.target += dTheta;
        phiSpring.target = Math.max(0.24, Math.min(Math.PI - 0.28, phiSpring.target + dPhi));
        orbitVelTheta = dTheta * 28;
        orbitVelPhi = dPhi * 28;
        setHoveredInfo(null);
      } else if (e.pointerType === 'mouse' && rect.width > 0 && rect.height > 0) {
        const nx = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
        const ny = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
        parallaxX.target = nx * 0.055;
        parallaxY.target = ny * 0.04;

        const hit = hitTestNode(e.clientX, e.clientY);
        if (hit) {
          const { dataset: ds, topology: topo } = stateRef.current;
          const clusterId = ds.clusters[hit.nodeId] ?? 0;
          const paper = ds.papers?.[hit.nodeId];
          setHoveredInfo({
            nodeId: hit.nodeId,
            label: paper?.title ?? ds.labels[hit.nodeId] ?? `#${hit.nodeId}`,
            clusterName: paper?.category_name ?? getClusterDisplayName(ds, clusterId),
            maxLayer: topo.node_max_layer[hit.nodeId] ?? 0,
            year: paper?.year,
            category: paper?.category,
            arxivId: paper?.arxiv_id,
            x: e.clientX - rect.left,
            y: e.clientY - rect.top,
          });
          renderer.domElement.style.cursor = 'pointer';
        } else {
          setHoveredInfo(null);
          renderer.domElement.style.cursor = 'grab';
        }
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      activePointers.delete(e.pointerId);
      if (activePointers.size < 2) {
        pinchStartDist = null;
      }
      if (isDragging) {
        isDragging = false;
        const moved = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
        if (moved < 6) {
          const hit = hitTestNode(e.clientX, e.clientY);
          if (hit) {
            stateRef.current.onSelectNode(hit.nodeId);
            cameraControlRef.current?.focusNode(hit.nodeId, hit.layer);
          }
        }
      }
      renderer.domElement.releasePointerCapture?.(e.pointerId);
    };

    const onPointerLeave = () => {
      parallaxX.target = 0;
      parallaxY.target = 0;
      setHoveredInfo(null);
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      radiusSpring.target = Math.max(
        5.5,
        Math.min(30, radiusSpring.target + e.deltaY * 0.012)
      );
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerup', onPointerUp);
    renderer.domElement.addEventListener('pointercancel', onPointerUp);
    renderer.domElement.addEventListener('pointerleave', onPointerLeave);
    renderer.domElement.addEventListener('wheel', onWheel, { passive: false });

    const resizeObserver = new ResizeObserver(() => {
      if (!container) return;
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    let rafId = 0;
    let lastTime = performance.now();

    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate);
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;

      const reduced = prefersReducedMotion();

      if (!isDragging && !reduced) {
        thetaSpring.target += orbitVelTheta * dt;
        phiSpring.target = Math.max(
          0.24,
          Math.min(Math.PI - 0.28, phiSpring.target + orbitVelPhi * dt)
        );
        const friction = Math.exp(-5.5 * dt);
        orbitVelTheta *= friction;
        orbitVelPhi *= friction;
      }

      const theta = reduced
        ? thetaSpring.target
        : stepSpring1D(thetaSpring, dt, 150, 22) + stepSpring1D(parallaxX, dt, 90, 18);
      const phi = reduced
        ? phiSpring.target
        : Math.max(
            0.22,
            Math.min(
              Math.PI - 0.24,
              stepSpring1D(phiSpring, dt, 150, 22) + stepSpring1D(parallaxY, dt, 90, 18)
            )
          );
      const radius = reduced ? radiusSpring.target : stepSpring1D(radiusSpring, dt, 170, 24);
      const [tx, ty, tz] = reduced
        ? [targetSpring.x.target, targetSpring.y.target, targetSpring.z.target]
        : stepSpring3D(targetSpring, dt, 130, 21);

      camera.position.set(
        tx + radius * Math.sin(phi) * Math.cos(theta),
        ty + radius * Math.cos(phi),
        tz + radius * Math.sin(phi) * Math.sin(theta)
      );
      camera.lookAt(tx, ty, tz);

      const objs = sceneObjectsRef.current;
      if (objs) {
        const [px, py, pz] = reduced
          ? [objs.pulseTarget.x, objs.pulseTarget.y, objs.pulseTarget.z]
          : stepSpring3D(objs.pulsePosSpring, dt, 240, 24);
        objs.activePulse.position.set(px, py, pz);
        objs.pulseRing.position.set(px, py, pz);
        objs.pulseRing.lookAt(camera.position);
        if (!reduced) {
          objs.queryBeaconGroup.children[0].rotation.y += dt * 0.9;
        }

        for (const key of ['hnsw', 'vamana', 'ivf_pq'] as const) {
          const rp = objs.racePulses[key];
          if (rp.active) {
            const [rx, ry, rz] = reduced
              ? [rp.target.x, rp.target.y, rp.target.z]
              : stepSpring3D(rp.spring, dt, 240, 24);
            rp.mesh.position.set(rx, ry, rz);
          }
        }
      }

      renderer.render(scene, camera);
    };

    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('pointercancel', onPointerUp);
      renderer.domElement.removeEventListener('pointerleave', onPointerLeave);
      renderer.domElement.removeEventListener('wheel', onWheel);
      renderer.dispose();
    };
  }, []);

  // Build static graph structure (layer planes, base edges, instanced spheres)
  useEffect(() => {
    const objs = sceneObjectsRef.current;
    if (!objs) return;

    disposeGroupChildren(objs.staticGroup);

    const group = objs.staticGroup;
    const isHnswView =
      mode === 'race' ||
      mode === 'filter_lab' ||
      (mode === 'build_lab' && buildLabKind === 'hnsw') ||
      ((mode === 'explore' || mode === 'byo') && algorithm === 'hnsw');

    const effectiveTopology =
      mode === 'build_lab' && buildLabKind === 'hnsw' && hnswBuildStage
        ? {
            max_layer: hnswBuildStage.max_layer,
            entry_node: topology.entry_node,
            node_max_layer: topology.node_max_layer,
            layer_edges: [hnswBuildStage.edges_l0, ...hnswBuildStage.edges_upper],
          }
        : topology;

    const maxLayer = effectiveTopology.max_layer;
    const isMultiLayer = isHnswView && maxLayer > 0;
    const activeMaxLayer = isMultiLayer ? maxLayer : 0;

    // 1. Translucent layer planes + hairline grids
    for (let l = 0; l <= activeMaxLayer; l++) {
      if (!visibleLayers[l]) continue;
      const y = getLayerY(l, topology.max_layer);
      const planeSize = l === 0 ? 12.6 : Math.max(8.4, 12.6 - l * 1.1);

      const planeGeo = new THREE.PlaneGeometry(planeSize, planeSize);
      const planeMat = new THREE.MeshBasicMaterial({
        color: l === 0 ? 0x0f172a : 0x111c33,
        transparent: true,
        opacity: l === 0 ? 0.34 : 0.2,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const plane = new THREE.Mesh(planeGeo, planeMat);
      plane.rotation.x = -Math.PI / 2;
      plane.position.y = y - 0.38;
      group.add(plane);

      const borderGeo = new THREE.EdgesGeometry(planeGeo);
      const borderMat = new THREE.LineBasicMaterial({
        color: l === activeMaxLayer && isMultiLayer ? 0x22d3ee : 0x334155,
        transparent: true,
        opacity: l === 0 ? 0.42 : 0.55,
      });
      const border = new THREE.LineSegments(borderGeo, borderMat);
      border.rotation.x = -Math.PI / 2;
      border.position.y = y - 0.375;
      group.add(border);

      const grid = new THREE.GridHelper(planeSize, l === 0 ? 12 : 8, 0x1e293b, 0x131b2c);
      grid.position.y = y - 0.37;
      const gridMats = Array.isArray(grid.material) ? grid.material : [grid.material];
      gridMats.forEach((m) => {
        m.transparent = true;
        m.opacity = l === 0 ? 0.32 : 0.22;
      });
      group.add(grid);
    }

    const activeNodeLimit =
      mode === 'build_lab' && buildLabKind === 'hnsw' && hnswBuildStage
        ? hnswBuildStage.node_count
        : dataset.count;

    const visibleNodeIds = renderNodeIds.filter((id) => id < activeNodeLimit);
    const renderedSet = new Set(visibleNodeIds);

    // 2. Vertical skip-connection pillars for promoted nodes (multi-layer views)
    if (isMultiLayer) {
      const pillarPositions: number[] = [];
      for (const id of visibleNodeIds) {
        const nodeMax = Math.min(activeMaxLayer, effectiveTopology.node_max_layer[id] ?? 0);
        if (nodeMax >= 1) {
          const p0 = getNodePosition(dataset, topology, scale, id, 0);
          const pTop = getNodePosition(dataset, topology, scale, id, nodeMax);
          pillarPositions.push(p0.x, p0.y, p0.z, pTop.x, pTop.y, pTop.z);
        }
      }
      if (pillarPositions.length > 0) {
        const pillarGeo = new THREE.BufferGeometry();
        pillarGeo.setAttribute(
          'position',
          new THREE.Float32BufferAttribute(pillarPositions, 3)
        );
        const pillarMat = new THREE.LineBasicMaterial({
          color: 0x22d3ee,
          transparent: true,
          opacity: 0.18,
        });
        group.add(new THREE.LineSegments(pillarGeo, pillarMat));
      }
    }

    // 3. Base Edges (or Build Lab Vamana Prune Diff edges)
    if (mode === 'build_lab' && buildLabKind === 'vamana' && vamanaPruneDiff) {
      const addEdgeLines = (edges: [number, number][], hex: number, opacity: number, limit = 1400) => {
        const pos: number[] = [];
        const stride = edges.length > limit ? Math.ceil(edges.length / limit) : 1;
        for (let i = 0; i < edges.length; i += stride) {
          const [u, v] = edges[i];
          if (!renderedSet.has(u) || !renderedSet.has(v)) continue;
          const pu = getNodePosition(dataset, topology, scale, u, 0);
          const pv = getNodePosition(dataset, topology, scale, v, 0);
          pos.push(pu.x, pu.y, pu.z, pv.x, pv.y, pv.z);
        }
        if (pos.length > 0) {
          const geo = new THREE.BufferGeometry();
          geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
          const mat = new THREE.LineBasicMaterial({
            color: hex,
            transparent: true,
            opacity,
          });
          group.add(new THREE.LineSegments(geo, mat));
        }
      };

      if (vamanaPass === 1) {
        addEdgeLines(vamanaPruneDiff.pass1_edges, 0x38bdf8, 0.34);
      } else {
        addEdgeLines(vamanaPruneDiff.pass2_edges, 0x475569, 0.16);
        addEdgeLines(vamanaPruneDiff.pruned_edges, 0xfb7185, 0.58, 900);
        addEdgeLines(vamanaPruneDiff.added_edges, 0x34d399, 0.78, 900);
      }
    } else {
      for (let l = 0; l <= activeMaxLayer; l++) {
        if (!visibleLayers[l]) continue;
        const edges = effectiveTopology.layer_edges[l] ?? [];
        const edgePositions: number[] = [];
        const maxEdgesForLayer = l === 0 ? 1800 : 900;
        const stride = edges.length > maxEdgesForLayer ? Math.ceil(edges.length / maxEdgesForLayer) : 1;

        for (let i = 0; i < edges.length; i += stride) {
          const [u, v] = edges[i];
          if (!renderedSet.has(u) || !renderedSet.has(v)) continue;
          const pu = getNodePosition(dataset, topology, scale, u, l);
          const pv = getNodePosition(dataset, topology, scale, v, l);
          edgePositions.push(pu.x, pu.y, pu.z, pv.x, pv.y, pv.z);
        }

        if (edgePositions.length > 0) {
          const geo = new THREE.BufferGeometry();
          geo.setAttribute('position', new THREE.Float32BufferAttribute(edgePositions, 3));
          const edgeColor =
            algorithm === 'vamana' && mode === 'explore'
              ? 0x34d399
              : l === 0
              ? 0x334155
              : l === 1
              ? 0x0284c7
              : 0x22d3ee;
          const mat = new THREE.LineBasicMaterial({
            color: edgeColor,
            transparent: true,
            opacity: l === 0 ? 0.15 : l === 1 ? 0.3 : 0.48,
          });
          group.add(new THREE.LineSegments(geo, mat));
        }
      }
    }

    // 4. GPU-instanced node spheres
    const instanceRefs: InstanceRef[] = [];
    for (let l = 0; l <= activeMaxLayer; l++) {
      if (!visibleLayers[l]) continue;
      for (const id of visibleNodeIds) {
        const nodeMax = isMultiLayer ? effectiveTopology.node_max_layer[id] ?? 0 : 0;
        if (nodeMax >= l) {
          instanceRefs.push({ nodeId: id, layer: l });
        }
      }
    }

    const sphereGeo = new THREE.SphereGeometry(0.068, 10, 8);
    const sphereMat = new THREE.MeshStandardMaterial({
      roughness: 0.35,
      metalness: 0.15,
    });
    const instancedMesh = new THREE.InstancedMesh(
      sphereGeo,
      sphereMat,
      Math.max(1, instanceRefs.length)
    );
    instancedMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    instanceRefs.forEach((ref, idx) => {
      const pos = getNodePosition(dataset, topology, scale, ref.nodeId, ref.layer);
      dummy.position.copy(pos);
      dummy.scale.setScalar(ref.layer > 0 ? 1.2 : 0.85);
      dummy.updateMatrix();
      instancedMesh.setMatrixAt(idx, dummy.matrix);
      color.setHex(getClusterColorHex(dataset.clusters[ref.nodeId] ?? 0));
      instancedMesh.setColorAt(idx, color);
    });
    instancedMesh.instanceMatrix.needsUpdate = true;
    if (instancedMesh.instanceColor) instancedMesh.instanceColor.needsUpdate = true;

    group.add(instancedMesh);
    objs.instancedMesh = instancedMesh;
    objs.instanceRefs = instanceRefs;
  }, [
    mode,
    dataset,
    topology,
    scale,
    algorithm,
    visibleLayers,
    renderNodeIds,
    buildLabKind,
    vamanaPass,
    vamanaPruneDiff,
    hnswBuildStage,
  ]);

  // Dynamic traversal, Query Star rays, Voronoi spheres, Race paths, Filter highlights
  useEffect(() => {
    const objs = sceneObjectsRef.current;
    if (!objs) return;

    const {
      traversalGroup,
      instancedMesh,
      instanceRefs,
      queryBeaconGroup,
      activePulse,
      pulseRing,
      racePulses,
    } = objs;

    disposeGroupChildren(traversalGroup);

    const isBuildLab = mode === 'build_lab';
    queryBeaconGroup.visible = !isBuildLab;

    // Position glowing 3D Query Star/Beacon at queryCoord
    const qWorld = coordToWorld(queryCoord, topology.max_layer, scale, 0);
    queryBeaconGroup.position.set(qWorld.x, qWorld.y + 0.34, qWorld.z);

    // Helper for drawing a luminous cylinder beam
    const addBeam = (from: THREE.Vector3, to: THREE.Vector3, hex: number, radius: number, opacity: number) => {
      const dir = new THREE.Vector3().subVectors(to, from);
      const len = dir.length();
      if (len < 0.001) return;
      const cylGeo = new THREE.CylinderGeometry(radius, radius, len, 8, 1);
      const cylMat = new THREE.MeshBasicMaterial({
        color: hex,
        transparent: true,
        opacity,
      });
      const beam = new THREE.Mesh(cylGeo, cylMat);
      beam.position.copy(from).addScaledVector(dir, 0.5);
      beam.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
      traversalGroup.add(beam);
    };

    // Hide race pulses unless in race mode
    for (const key of ['hnsw', 'vamana', 'ivf_pq'] as const) {
      racePulses[key].mesh.visible = false;
      racePulses[key].active = false;
    }

    const visitedNodes = new Set<number>();
    const resultNodes = new Set<number>();
    const prunedNodes = new Set<number>();
    const bridgeNodes = new Set<number>();

    if (mode === 'race' && raceResult) {
      activePulse.visible = false;
      pulseRing.visible = false;

      const racers: {
        key: 'hnsw' | 'vamana' | 'ivf_pq';
        trace: SearchTrace;
        color: number;
        multiLayer: boolean;
      }[] = [
        {
          key: 'hnsw',
          trace: raceResult.hnsw,
          color: ALGORITHM_CONFIGS.hnsw.accentHex,
          multiLayer: topology.max_layer > 0,
        },
        {
          key: 'vamana',
          trace: raceResult.vamana,
          color: ALGORITHM_CONFIGS.vamana.accentHex,
          multiLayer: false,
        },
        {
          key: 'ivf_pq',
          trace: raceResult.ivf_pq,
          color: ALGORITHM_CONFIGS.ivf_pq.accentHex,
          multiLayer: false,
        },
      ];

      for (const racer of racers) {
        const steps = racer.trace.steps;
        if (steps.length === 0) continue;
        const clamped = Math.max(0, Math.min(steps.length - 1, raceStep));
        const activeSteps = steps.slice(0, clamped + 1);

        let prevLayer = racer.trace.max_layer;
        for (let i = 0; i < activeSteps.length; i++) {
          const st = activeSteps[i];
          const stepLayer = racer.multiLayer ? Math.min(topology.max_layer, st.layer) : 0;
          visitedNodes.add(st.to_node);
          if (st.from_node !== null) visitedNodes.add(st.from_node);
          if (st.kind === 'result') resultNodes.add(st.to_node);

          if (st.from_node !== null && (i === activeSteps.length - 1 || st.kind !== 'evaluate')) {
            const fromLayer = st.kind === 'layer_descend' ? prevLayer : stepLayer;
            const pFrom = getNodePosition(dataset, topology, scale, st.from_node, fromLayer);
            const pTo = getNodePosition(dataset, topology, scale, st.to_node, stepLayer);
            addBeam(pFrom, pTo, racer.color, i === activeSteps.length - 1 ? 0.036 : 0.02, i === activeSteps.length - 1 ? 0.95 : 0.58);
          }
          prevLayer = stepLayer;
        }

        const headStep = activeSteps[activeSteps.length - 1];
        const headLayer = racer.multiLayer ? Math.min(topology.max_layer, headStep.layer) : 0;
        const headPos = getNodePosition(dataset, topology, scale, headStep.to_node, headLayer);
        const rp = racePulses[racer.key];
        rp.target.copy(headPos);
        setSpring3DTarget(rp.spring, headPos.x, headPos.y, headPos.z);
        rp.active = true;
        rp.mesh.visible = true;
      }

      // Draw subtle rays from Query Star to HNSW top-10 results when near end of race
      const maxRaceSteps = Math.max(
        raceResult.hnsw.steps.length,
        raceResult.vamana.steps.length,
        raceResult.ivf_pq.steps.length
      );
      if (raceStep >= Math.max(1, maxRaceSteps - 3)) {
        for (const r of raceResult.hnsw.results.slice(0, 10)) {
          const p = getNodePosition(dataset, topology, scale, r.id, 0);
          addBeam(queryBeaconGroup.position, p, 0xf8fafc, 0.008, 0.28);
        }
      }
    } else if (isBuildLab) {
      activePulse.visible = false;
      pulseRing.visible = false;
    } else {
      const activeTrace = mode === 'filter_lab' && filterResult ? filterResult.trace : trace;
      const isMultiLayer =
        (algorithm === 'hnsw' || mode === 'filter_lab') && topology.max_layer > 0;
      const clampedStep = Math.max(0, Math.min(activeTrace.steps.length - 1, currentStep));
      const activeSteps = activeTrace.steps.slice(0, clampedStep + 1);
      const currentTraceStep = activeTrace.steps[clampedStep];

      const probedClusterAnchors = new Set<number>();
      for (const st of activeSteps) {
        visitedNodes.add(st.to_node);
        if (st.from_node !== null) visitedNodes.add(st.from_node);
        if (st.kind === 'result') resultNodes.add(st.to_node);
        if (st.kind === 'prune') prunedNodes.add(st.to_node);
        if (st.kind === 'cluster_probe' && voronoiCentroids.length > 0) {
          const repCoord = dataset.coords3d[st.to_node] ?? [0, 0, 0];
          let nearestId = voronoiCentroids[0].id;
          let nearestDist = Number.POSITIVE_INFINITY;
          for (const vc of voronoiCentroids) {
            const d = Math.hypot(
              repCoord[0] - vc.coord3d[0],
              repCoord[1] - vc.coord3d[1],
              repCoord[2] - vc.coord3d[2]
            );
            if (d < nearestDist) {
              nearestDist = d;
              nearestId = vc.id;
            }
          }
          probedClusterAnchors.add(nearestId);
        }
      }

      if (mode === 'filter_lab' && filterResult) {
        for (const b of filterResult.bridgeNodes) {
          bridgeNodes.add(b);
        }
        for (const r of filterResult.trace.results) {
          resultNodes.add(r.id);
        }
      }

      // Translucent 3D Voronoi cluster spheres when IVF-PQ is selected
      if ((mode === 'explore' || mode === 'byo') && algorithm === 'ivf_pq') {
        const y0 = getLayerY(0, topology.max_layer);
        for (const vc of voronoiCentroids) {
          const isProbed = probedClusterAnchors.has(vc.id);
          const centerWorld = coordToWorld(vc.coord3d, topology.max_layer, scale, 0);
          centerWorld.y = y0 + vc.coord3d[1] * scale.yReliefScale;
          const worldRadius = Math.max(0.55, Math.min(2.6, vc.radius * scale.xzScale * 0.72));

          const sphereGeo = new THREE.SphereGeometry(worldRadius, 20, 16);
          const sphereMat = new THREE.MeshBasicMaterial({
            color: isProbed ? 0xf59e0b : 0x334155,
            transparent: true,
            opacity: isProbed ? 0.14 : 0.035,
            depthWrite: false,
          });
          const cellMesh = new THREE.Mesh(sphereGeo, sphereMat);
          cellMesh.position.copy(centerWorld);
          traversalGroup.add(cellMesh);

          const wireGeo = new THREE.EdgesGeometry(sphereGeo, 24);
          const wireMat = new THREE.LineBasicMaterial({
            color: isProbed ? 0xfbbf24 : 0x475569,
            transparent: true,
            opacity: isProbed ? 0.45 : 0.12,
          });
          const wire = new THREE.LineSegments(wireGeo, wireMat);
          wire.position.copy(centerWorld);
          traversalGroup.add(wire);

          if (isProbed) {
            const centroidOrb = new THREE.Mesh(
              new THREE.OctahedronGeometry(0.14, 0),
              new THREE.MeshBasicMaterial({ color: 0xfbbf24 })
            );
            centroidOrb.position.copy(centerWorld);
            traversalGroup.add(centroidOrb);
            addBeam(queryBeaconGroup.position, centerWorld, 0xf59e0b, 0.015, 0.52);
          }
        }
      }

      let prevLayer = activeTrace.max_layer;
      for (let i = 0; i < activeSteps.length; i++) {
        const st = activeSteps[i];
        const stepLayer = isMultiLayer ? Math.min(topology.max_layer, st.layer) : 0;
        const meta = STEP_KIND_META[st.kind];
        const isCurrent = i === activeSteps.length - 1;

        if (st.from_node !== null && (isCurrent || st.kind !== 'evaluate')) {
          const fromLayer = st.kind === 'layer_descend' ? prevLayer : stepLayer;
          const pFrom = getNodePosition(dataset, topology, scale, st.from_node, fromLayer);
          const pTo = getNodePosition(dataset, topology, scale, st.to_node, stepLayer);
          addBeam(pFrom, pTo, meta.hex, isCurrent ? 0.042 : 0.022, isCurrent ? 0.96 : 0.62);
        }
        prevLayer = stepLayer;
      }

      // Luminous rays from Query Star to retrieved top-10 neighbors when trace reaches final steps
      if (clampedStep >= Math.max(0, activeTrace.steps.length - 4)) {
        for (const r of activeTrace.results.slice(0, 10)) {
          const pTo = getNodePosition(dataset, topology, scale, r.id, 0);
          addBeam(queryBeaconGroup.position, pTo, 0x34d399, 0.009, 0.34);
        }
      }

      if (currentTraceStep) {
        const pulseLayer = isMultiLayer
          ? Math.min(topology.max_layer, currentTraceStep.layer)
          : 0;
        const targetPos = getNodePosition(
          dataset,
          topology,
          scale,
          currentTraceStep.to_node,
          pulseLayer
        );
        const stepHex = STEP_KIND_META[currentTraceStep.kind].hex;
        (activePulse.material as THREE.MeshBasicMaterial).color.setHex(stepHex);
        (pulseRing.material as THREE.MeshBasicMaterial).color.setHex(stepHex);

        objs.pulseTarget.copy(targetPos);
        if (objs.lastStepForPulse === -1) {
          snapSpring3D(objs.pulsePosSpring, targetPos.x, targetPos.y, targetPos.z);
        } else {
          setSpring3DTarget(objs.pulsePosSpring, targetPos.x, targetPos.y, targetPos.z);
        }
        objs.lastStepForPulse = clampedStep;
        activePulse.visible = true;
        pulseRing.visible = true;
      } else {
        activePulse.visible = false;
        pulseRing.visible = false;
      }
    }

    // Update instanced node colors & scales
    if (instancedMesh) {
      const dummy = new THREE.Object3D();
      const color = new THREE.Color();
      const activeTrace = mode === 'filter_lab' && filterResult ? filterResult.trace : trace;
      const clampedStep = Math.max(0, Math.min(activeTrace.steps.length - 1, currentStep));
      const currentTraceStep = activeTrace.steps[clampedStep];
      const isMultiLayer =
        (algorithm === 'hnsw' || mode === 'filter_lab') && topology.max_layer > 0;
      const activeNodeId =
        mode === 'explore' || mode === 'byo' || mode === 'filter_lab'
          ? currentTraceStep?.to_node ?? -1
          : -1;
      const activeNodeLayer = currentTraceStep
        ? isMultiLayer
          ? Math.min(topology.max_layer, currentTraceStep.layer)
          : 0
        : -1;

      instanceRefs.forEach((ref, idx) => {
        const pos = getNodePosition(dataset, topology, scale, ref.nodeId, ref.layer);
        dummy.position.copy(pos);

        let scaleNode = ref.layer > 0 ? 1.18 : 0.8;

        if (mode === 'filter_lab' && filterResult) {
          const matchesFilter = (dataset.clusters[ref.nodeId] ?? 0) === filterResult.clusterId;
          if (queryId !== null && ref.nodeId === queryId && ref.layer === 0) {
            color.setHex(0xffffff);
            scaleNode = 2.1;
          } else if (resultNodes.has(ref.nodeId) && ref.layer === 0) {
            color.setHex(0x34d399);
            scaleNode = 1.95;
          } else if (bridgeNodes.has(ref.nodeId)) {
            color.setHex(0xf59e0b);
            scaleNode = 1.65;
          } else if (matchesFilter) {
            color.setHex(0x22d3ee);
            scaleNode = 1.25;
          } else {
            color.setHex(0x334155);
            color.multiplyScalar(0.32);
            scaleNode = 0.55;
          }
        } else if (mode === 'build_lab') {
          if (buildLabKind === 'hnsw' && hnswBuildStage) {
            const isRecent = ref.nodeId >= Math.floor(hnswBuildStage.node_count * 0.82);
            if (isRecent) {
              color.setHex(0x22d3ee);
              scaleNode = 1.35;
            } else {
              color.setHex(getClusterColorHex(dataset.clusters[ref.nodeId] ?? 0));
              color.multiplyScalar(0.72);
            }
          } else {
            color.setHex(getClusterColorHex(dataset.clusters[ref.nodeId] ?? 0));
            color.multiplyScalar(0.75);
          }
        } else {
          if (queryId !== null && ref.nodeId === queryId && ref.layer === 0) {
            color.setHex(0xffffff);
            scaleNode = 2.15;
          } else if (ref.nodeId === activeNodeId && ref.layer === activeNodeLayer) {
            color.setHex(STEP_KIND_META[currentTraceStep?.kind ?? 'hop'].hex);
            scaleNode = 2.05;
          } else if (resultNodes.has(ref.nodeId) && ref.layer === 0) {
            color.setHex(0x34d399);
            scaleNode = 1.8;
          } else if (prunedNodes.has(ref.nodeId)) {
            color.setHex(0xfb7185);
            scaleNode = 1.2;
          } else if (visitedNodes.has(ref.nodeId)) {
            color.setHex(0x22d3ee);
            scaleNode = 1.38;
          } else {
            color.setHex(getClusterColorHex(dataset.clusters[ref.nodeId] ?? 0));
            color.multiplyScalar(0.62);
          }
        }

        dummy.scale.setScalar(scaleNode);
        dummy.updateMatrix();
        instancedMesh.setMatrixAt(idx, dummy.matrix);
        instancedMesh.setColorAt(idx, color);
      });

      instancedMesh.instanceMatrix.needsUpdate = true;
      if (instancedMesh.instanceColor) instancedMesh.instanceColor.needsUpdate = true;
    }
  }, [
    mode,
    dataset,
    topology,
    scale,
    trace,
    algorithm,
    queryId,
    queryCoord,
    currentStep,
    voronoiCentroids,
    raceResult,
    raceStep,
    filterResult,
    buildLabKind,
    hnswBuildStage,
  ]);

  if (!webglSupported) {
    return (
      <div className="relative flex h-full w-full flex-col items-center justify-center bg-[#07090E] p-6 text-center">
        <div className="max-w-lg rounded-xl border border-slate-800 bg-slate-900/70 p-6">
          <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-400">
            <Layers className="h-5 w-5" />
          </div>
          <h3 className="text-base font-semibold text-slate-100">
            WebGL Fallback — Topological Summary
          </h3>
          <p className="mt-1.5 text-sm text-slate-400">
            Hardware WebGL is unavailable in this browser context. All search traces, Race Mode
            scoreboards, Filter Lab comparisons, and benchmark charts remain fully interactive.
          </p>
          <div className="mt-4 grid grid-cols-2 gap-2 text-left font-mono text-xs text-slate-300">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <div className="text-slate-500">Vectors</div>
              <div className="mt-0.5 text-slate-100">{dataset.count.toLocaleString()}</div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <div className="text-slate-500">Max Layer</div>
              <div className="mt-0.5 text-slate-100">L{topology.max_layer}</div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  const selectedPaper = queryId !== null ? dataset.papers?.[queryId] : undefined;
  const selectedCatColor = selectedPaper
    ? ARXIV_CATEGORY_META[selectedPaper.category]?.color ?? '#22D3EE'
    : '#22D3EE';

  return (
    <div className="relative h-full w-full overflow-hidden bg-[#07090E]">
      <div
        ref={containerRef}
        className="h-full w-full select-none"
        aria-label="3D Vector Atlas ANN Graph Canvas — drag to orbit, scroll or pinch to zoom, click any node to search"
      />

      {selectedPaper && mode === 'explore' && (
        <div className="pointer-events-none absolute left-1/2 top-3 z-20 hidden max-w-md -translate-x-1/2 items-center gap-2 rounded-full border border-slate-700/70 bg-[#0C1018]/90 px-3 py-1.5 shadow-lg backdrop-blur-md xl:flex">
          <span
            className="shrink-0 rounded px-1.5 py-0.5 font-mono text-[10px] font-medium"
            style={{
              backgroundColor: `${selectedCatColor}1A`,
              color: selectedCatColor,
            }}
          >
            {selectedPaper.category} · {selectedPaper.year}
          </span>
          <span className="truncate text-xs font-medium text-slate-100">
            {selectedPaper.title}
          </span>
        </div>
      )}

      <button
        type="button"
        onClick={() => cameraControlRef.current?.reset()}
        title="Reset 3D camera orbit"
        className="absolute right-3 top-3 z-20 inline-flex items-center gap-1.5 rounded-lg border border-slate-700/60 bg-[#0C1018]/90 px-2.5 py-1.5 font-mono text-[11px] text-slate-300 backdrop-blur-md transition hover:border-cyan-400/50 hover:text-cyan-300 lg:right-[340px]"
      >
        <RotateCcw className="h-3.5 w-3.5" />
        Reset View
      </button>

      {hoveredInfo && (
        <div
          className="pointer-events-none absolute z-30 max-w-xs rounded-xl border border-cyan-400/40 bg-[#0A0E17]/95 px-3 py-2 shadow-2xl backdrop-blur-md"
          style={{
            left: Math.max(12, Math.min(hoveredInfo.x + 14, (containerRef.current?.clientWidth ?? 800) - 310)),
            top: Math.max(12, hoveredInfo.y - 56),
          }}
        >
          <div className="flex flex-wrap items-center gap-1.5">
            {hoveredInfo.category && (
              <span
                className="rounded px-1.5 py-0.5 font-mono text-[10px] font-medium"
                style={{
                  backgroundColor: `${ARXIV_CATEGORY_META[hoveredInfo.category]?.color ?? '#22D3EE'}20`,
                  color: ARXIV_CATEGORY_META[hoveredInfo.category]?.color ?? '#22D3EE',
                }}
              >
                {hoveredInfo.category}
              </span>
            )}
            {hoveredInfo.year && (
              <span className="font-mono text-[10px] text-slate-300 tabular-nums">
                {hoveredInfo.year}
              </span>
            )}
            <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
              L{hoveredInfo.maxLayer}
            </span>
          </div>
          <div className="mt-1 line-clamp-2 text-xs font-semibold leading-snug text-slate-100">
            {hoveredInfo.label}
          </div>
          <div className="mt-1 font-mono text-[10px] text-slate-400">
            {hoveredInfo.arxivId ? `arXiv:${hoveredInfo.arxivId} · ` : `#${hoveredInfo.nodeId} · `}
            {hoveredInfo.clusterName} · Click to query
          </div>
        </div>
      )}
    </div>
  );
};
