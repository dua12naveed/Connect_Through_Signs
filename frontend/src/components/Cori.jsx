
import { Suspense, useEffect, useMemo, useRef } from "react";
import { Canvas } from "@react-three/fiber";
import {
  OrbitControls,
  useAnimations,
  useGLTF,
} from "@react-three/drei";
import { clone } from "three/addons/utils/SkeletonUtils.js";
import * as THREE from "three";
import { RotateCcw, ZoomIn, ZoomOut } from "lucide-react";

function CoriModel() {
  const groupRef = useRef();

  const { scene, animations } = useGLTF("/model/Cori.glb");

  
const model = useMemo(() => {
  const clonedModel = clone(scene);

  // Hide only the large floor plane.
  // Keep Contact_Shadow and all character parts untouched.
  clonedModel.traverse((object) => {
    if (object.isMesh && object.name === "Shadow_Catcher") {
      object.visible = false;
    }
  });

  // Original sizing and positioning — unchanged.
  const box = new THREE.Box3().setFromObject(clonedModel);
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());

  const desiredHeight = 2.7;
  const scale = size.y > 0 ? desiredHeight / size.y : 1;

  clonedModel.scale.setScalar(scale);

  clonedModel.position.set(
    -center.x * scale,
    -box.min.y * scale,
    -center.z * scale
  );

  return clonedModel;
}, [scene]);


  const { actions, names, mixer } = useAnimations(
    animations,
    groupRef
  );

  useEffect(() => {
    if (!names.length) {
      console.warn("Cori has no animation clips.");
      return;
    }

    let isActive = true;
    const timers = [];
    const activeActions = new Set();

    const getAction = (name) => actions[name];

    // Play a clip repeatedly with a smooth fade.
    function startLoop(name, speed = 1, fade = 0.3) {
      const action = getAction(name);

      if (!action) return;

      action.reset();
      action.enabled = true;
      action.setEffectiveTimeScale(speed);
      action.setEffectiveWeight(1);
      action.setLoop(THREE.LoopRepeat, Infinity);
      action.clampWhenFinished = false;
      action.fadeIn(fade).play();

      activeActions.add(action);

      console.log("Cori animation running:", name);
    }

    // Play an animation once, then optionally repeat it
    // after a short pause.
    function playRepeated(
      name,
      delay,
      repeatDelay,
      speed = 1,
      fade = 0.2
    ) {
      const action = getAction(name);

      if (!action) {
        console.warn("Animation not found:", name);
        return;
      }

      function play() {
        if (!isActive) return;

        action.reset();
        action.enabled = true;
        action.setEffectiveTimeScale(speed);
        action.setEffectiveWeight(1);
        action.setLoop(THREE.LoopOnce, 1);
        action.clampWhenFinished = true;
        action.fadeIn(fade).play();

        activeActions.add(action);
      }

      const firstTimer = setTimeout(play, delay);
      timers.push(firstTimer);

      function scheduleNext() {
        if (!isActive) return;

        const timer = setTimeout(() => {
          if (!isActive) return;

          play();
          scheduleNext();
        }, repeatDelay);

        timers.push(timer);
      }

      scheduleNext();
    }

    // 1. Main character animation.
    // This remains active continuously.
    startLoop("AstronautAction", 1, 0.4);

    // 2. Continuous gentle body and head movement.
    // These loops run alongside the main animation.
    startLoop("Body_PivotAction", 0.8, 0.4);
    startLoop("Head_PivotAction", 0.85, 0.4);

    // 3. Frequent natural eye movement / blinking.
    // Both eyes are synchronized.
    playRepeated("Eye_LAction", 1500, 2600, 1.2);
    playRepeated("Eye_RAction", 1500, 2600, 1.2);

    // Eye highlights move continuously.
    startLoop("Eye_Highlight_LAction", 0.9, 0.3);
    startLoop("Eye_Highlight_RAction", 0.9, 0.3);

    // 4. Arm movements.
    // Left and right arms move together.
    playRepeated("Arm_Pivot_LAction", 1000, 4200, 1.15);
    playRepeated("Arm_Pivot_RAction", 1000, 4200, 1.15);

    // 5. Leg movements.
    // These repeat more frequently for lively movement.
    playRepeated("Leg_Pivot_LAction", 2200, 3800, 1.15);
    playRepeated("Leg_Pivot_RAction", 2200, 3800, 1.15);

    // Cleanup when Cori leaves the page.
    return () => {
      isActive = false;

      timers.forEach((timer) => clearTimeout(timer));

      activeActions.forEach((action) => {
        action.fadeOut(0.15);
        action.stop();
      });

      mixer.stopAllAction();
    };
  }, [actions, mixer, names]);

  return (
    <group ref={groupRef}>
      <primitive object={model} />
    </group>
  );
}

export default function Cori({
  label = "Cori – Sign Avatar",
  fullPage = false,
}) {
  const controlsRef = useRef();

  return (
    <section
      className={`cori-viewer ${
        fullPage ? "cori-viewer-fullpage" : ""
      }`}
    >
      <div className="cori-stage">
        <Canvas
          gl={{ alpha: true, antialias: true }}
          camera={{
            position: [0, 1.5, 4.5],
            fov: 35,
          }}
          dpr={[1, 2]}
        >
          <color attach="background" args={["#171416"]} />

          <ambientLight intensity={1.5} />

          <directionalLight
            position={[3, 5, 4]}
            intensity={2.2}
          />

          <directionalLight
            position={[-3, 2, -3]}
            intensity={1.2}
          />

          <Suspense fallback={null}>
            <CoriModel />
          </Suspense>

          <OrbitControls
            ref={controlsRef}
            enableRotate
            enableZoom
            enablePan
            minDistance={1.5}
            maxDistance={12}
            minPolarAngle={0.01}
            maxPolarAngle={Math.PI - 0.01}
            target={[0, 1.3, 0]}
            rotateSpeed={0.8}
            zoomSpeed={0.9}
            panSpeed={0.8}
          />
        </Canvas>

        <div className="cori-stage-heading">
          <span className="cori-live-dot" />
          <strong>{label}</strong>

          <span className="cori-stage-hint">
            Drag to rotate · Scroll to zoom
          </span>
        </div>

        <div className="cori-view-controls">
          <button
            type="button"
            title="Zoom in"
            onClick={() => {
              controlsRef.current?.dollyIn(1.2);
              controlsRef.current?.update();
            }}
          >
            <ZoomIn size={18} />
          </button>

          <button
            type="button"
            title="Zoom out"
            onClick={() => {
              controlsRef.current?.dollyOut(1.2);
              controlsRef.current?.update();
            }}
          >
            <ZoomOut size={18} />
          </button>

          <button
            type="button"
            title="Reset view"
            onClick={() => controlsRef.current?.reset()}
          >
            <RotateCcw size={18} />
          </button>
        </div>
      </div>
    </section>
  );
}

useGLTF.preload("/model/Cori.glb");
