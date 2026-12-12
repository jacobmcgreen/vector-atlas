/**
 * Damped spring physics helpers (Hooke's law + viscous damping).
 * Used for 3D camera focus, orbit inertia, and cursor depth spring-back
 * so motion settles naturally without linear or generic ease-in-out curves.
 */

export interface SpringState1D {
  value: number;
  velocity: number;
  target: number;
}

export function createSpring1D(initial = 0): SpringState1D {
  return { value: initial, velocity: 0, target: initial };
}

export function stepSpring1D(
  state: SpringState1D,
  dt: number,
  stiffness = 180,
  damping = 22
): number {
  const clampedDt = Math.min(Math.max(dt, 0.0005), 0.05);
  const force = (state.target - state.value) * stiffness;
  const damper = -state.velocity * damping;
  state.velocity += (force + damper) * clampedDt;
  state.value += state.velocity * clampedDt;
  return state.value;
}

export interface SpringState3D {
  x: SpringState1D;
  y: SpringState1D;
  z: SpringState1D;
}

export function createSpring3D(x = 0, y = 0, z = 0): SpringState3D {
  return {
    x: createSpring1D(x),
    y: createSpring1D(y),
    z: createSpring1D(z),
  };
}

export function setSpring3DTarget(s: SpringState3D, x: number, y: number, z: number): void {
  s.x.target = x;
  s.y.target = y;
  s.z.target = z;
}

export function snapSpring3D(s: SpringState3D, x: number, y: number, z: number): void {
  s.x.value = s.x.target = x;
  s.y.value = s.y.target = y;
  s.z.value = s.z.target = z;
  s.x.velocity = s.y.velocity = s.z.velocity = 0;
}

export function stepSpring3D(
  s: SpringState3D,
  dt: number,
  stiffness = 160,
  damping = 21
): [number, number, number] {
  return [
    stepSpring1D(s.x, dt, stiffness, damping),
    stepSpring1D(s.y, dt, stiffness, damping),
    stepSpring1D(s.z, dt, stiffness, damping),
  ];
}

export function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}
