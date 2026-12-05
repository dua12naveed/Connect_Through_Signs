
import { Suspense, useEffect, useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { useAnimations, useGLTF } from "@react-three/drei";
import { clone } from "three/addons/utils/SkeletonUtils.js";
import * as THREE from "three";

function CoriModel() {
  const { scene, animations } = useGLTF("/model/Cori.glb");

  
const model = useMemo(() => {
  const cloned = clone(scene);

  cloned.traverse((object) => {
    if (object.isMesh) {
      // Hide the large floor plane.
      if (object.name === "Shadow_Catcher") {
        object.visible = false;
        return;
      }

      // Preserve shadows for all character meshes.
      object.castShadow = true;
      object.receiveShadow = true;
    }
  });

  return cloned;
}, [scene]);


  const { actions } = useAnimations(animations, model);

  useEffect(() => {
    const timers = [];

    function playOnce(name, delay, pause = 0, speed = 1) {
      const action = actions[name];
      if (!action) {
        console.warn(`Cori animation not found: ${name}`);
        return;
      }

      const play = () => {
        action.reset();
        action.setLoop(THREE.LoopOnce, 1);
        action.clampWhenFinished = true;
        action.timeScale = speed;
        action.play();

        const duration = (action.getClip().duration / speed) * 1000;

        const timer = setTimeout(play, duration + pause);
        timers.push(timer);
      };

      const firstTimer = setTimeout(play, delay);
      timers.push(firstTimer);
    }

    // Gentle head movement
    const head = actions["Head_PivotAction"];
    if (head) {
      head.reset();
      head.setLoop(THREE.LoopRepeat, Infinity);
      head.timeScale = 0.65;
      head.play();
    }

   // More frequent blinking
playOnce("Eye_LAction", 500, 700, 1);
playOnce("Eye_RAction", 500, 700, 1);

// More frequent right-arm movement
playOnce("Arm_Pivot_RAction", 1000, 1200, 0.85);

    return () => {
      timers.forEach(clearTimeout);
      Object.values(actions).forEach((action) => action?.stop());
    };
  }, [actions]);

  return (
    <primitive
      object={model}
      scale={1.4}
      position={[0, -1.5, 0]}
    />
  );
}

function CoriDashboard() {
  return (
    <div className="cori-dashboard-stage">
      <Canvas
  frameloop="always"
  camera={{ position: [0, 0.9, 5.2], fov: 35 }}
  gl={{ alpha: true, antialias: true }}
>
        <ambientLight intensity={1.8} />
        <directionalLight position={[3, 4, 5]} intensity={2.2} />
        <directionalLight position={[-3, 2, -2]} intensity={1} />

        <Suspense fallback={null}>
          <CoriModel />
        </Suspense>
      </Canvas>
    </div>
  );
}

useGLTF.preload("/model/Cori.glb");

export default CoriDashboard;
