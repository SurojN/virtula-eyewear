"use client";

import { useEffect, useRef } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

function disposeModel(root: THREE.Object3D) {
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>();

  root.traverse((child) => {
    if (!(child instanceof THREE.Mesh)) return;

    geometries.add(child.geometry);

    const meshMaterials = Array.isArray(child.material)
      ? child.material
      : [child.material];

    for (const material of meshMaterials) {
      materials.add(material);

      for (const value of Object.values(material)) {
        if (value instanceof THREE.Texture) {
          textures.add(value);
        }
      }
    }
  });

  geometries.forEach((geometry) => geometry.dispose());
  textures.forEach((texture) => texture.dispose());
  materials.forEach((material) => material.dispose());
}

export default function GlbProductPreview({
  src,
  label,
}: {
  src: string;
  label: string;
}) {
  const hostRef = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const previewHost: HTMLSpanElement = host;

    let active = false;
    let disposed = false;
    let generation = 0;

    let renderer: THREE.WebGLRenderer | null = null;
    let scene: THREE.Scene | null = null;
    let camera: THREE.PerspectiveCamera | null = null;
    let model: THREE.Group | null = null;
    let pendingModel: THREE.Group | null = null;

    let resizeObserver: ResizeObserver | null = null;
    let intersectionObserver: IntersectionObserver | null = null;

    function render() {
      if (!renderer || !scene || !camera) return;

      const width = previewHost.clientWidth;
      const height = previewHost.clientHeight;

      if (!width || !height) return;

      renderer.setSize(width, height, false);

      camera.aspect = width / height;
      camera.updateProjectionMatrix();

      renderer.render(scene, camera);
    }

    function cleanupPreview() {
      active = false;
      generation++;

      resizeObserver?.disconnect();
      resizeObserver = null;

      if (model) {
        disposeModel(model);
        model = null;
      }
      if (pendingModel) {
        disposeModel(pendingModel);
        pendingModel = null;
      }

      if (renderer) {
        renderer.dispose();
        renderer.domElement.remove();
        renderer = null;
      }

      scene = null;
      camera = null;

      delete previewHost.dataset.previewReady;
    }

    async function startPreview() {
      if (disposed || active) return;

      active = true;

      const currentGeneration = ++generation;

      delete previewHost.dataset.previewError;

      try {
        renderer = new THREE.WebGLRenderer({
          alpha: true,
          antialias: true,
          powerPreference: "low-power",
        });

        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));

        renderer.outputColorSpace = THREE.SRGBColorSpace;
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.15;

        renderer.domElement.style.width = "100%";
        renderer.domElement.style.height = "100%";
        renderer.domElement.style.display = "block";
        renderer.domElement.style.pointerEvents = "none";

        previewHost.appendChild(renderer.domElement);

        scene = new THREE.Scene();

        scene.add(new THREE.AmbientLight(0xffffff, 2));

        const keyLight = new THREE.DirectionalLight(0xffffff, 3.2);
        keyLight.position.set(-3, 5, 8);
        scene.add(keyLight);

        const fillLight = new THREE.DirectionalLight(0xdbe8ff, 1.3);
        fillLight.position.set(4, 1, 3);
        scene.add(fillLight);

        camera = new THREE.PerspectiveCamera(35, 1, 0.1, 100);
        camera.position.set(0, 0, 6);
        camera.lookAt(0, 0, 0);

        resizeObserver = new ResizeObserver(render);
        resizeObserver.observe(previewHost);

        const gltf = await new GLTFLoader().loadAsync(src);
        pendingModel = gltf.scene;

        // Ignore results from an outdated or unmounted preview.
        if (disposed || !active || currentGeneration !== generation) {
          disposeModel(gltf.scene);
          pendingModel = null;
          return;
        }

        model = gltf.scene;
        pendingModel = null;

        const bounds = new THREE.Box3().setFromObject(model);
        const size = bounds.getSize(new THREE.Vector3());
        const center = bounds.getCenter(new THREE.Vector3());

        if (
          !Number.isFinite(size.x) ||
          !Number.isFinite(size.y) ||
          !Number.isFinite(size.z) ||
          size.x <= 0 ||
          size.y <= 0 ||
          size.z < 0
        ) {
          throw new Error("Invalid GLB model dimensions");
        }

        // Fit the complete model inside the preview.
        const maxDimension = Math.max(size.x, size.y, size.z);
        const normalization = 3.2 / maxDimension;

        model.scale.setScalar(normalization);

        model.position.set(
          -center.x * normalization,
          -center.y * normalization,
          -center.z * normalization,
        );

        model.rotation.y = -0.18;

        scene.add(model);

        previewHost.dataset.previewReady = "true";

        render();
      } catch (error) {
        if (!disposed && active && currentGeneration === generation) {
          console.error("GLB preview failed:", error);

          previewHost.dataset.previewError = "true";

          // Release resources instead of leaving a broken renderer active.
          cleanupPreview();
          previewHost.dataset.previewError = "true";
        }
      }
    }

    if ("IntersectionObserver" in window) {
      intersectionObserver = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            if (entry.isIntersecting) {
              void startPreview();
            } else if (active) {
              cleanupPreview();
            }
          }
        },
        {
          rootMargin: "180px 0px",
        },
      );

      intersectionObserver.observe(previewHost);
    } else {
      void startPreview();
    }

    return () => {
      disposed = true;

      intersectionObserver?.disconnect();
      cleanupPreview();
    };
  }, [src]);

  return (
    <span
      ref={hostRef}
      className="glb-product-preview"
      role="img"
      aria-label={`${label} 3D model preview`}
    >
      <span className="preview-loading" aria-hidden="true">
        Loading 3D frame…
      </span>

      <span className="preview-error" aria-hidden="true">
        Preview unavailable
      </span>
    </span>
  );
}
