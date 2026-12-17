model SharedHydraulicDrive
  "Two mechanical ports connected to one pressure supply"
  input Real liftValve(unit="1");
  input Real turnValve(unit="1");
  input Real rodPosition(unit="m");
  input Real rodSpeed(unit="m/s");
  input Real shaftSpeed(unit="rad/s");
  output Real rodForce(unit="N");
  output Real shaftTorque(unit="N.m");
  parameter Real initialPressure(unit="Pa") = 1e6;
  output Real pressure(unit="Pa", start=initialPressure, fixed=true);
  parameter Real area(unit="m2") = 5e-6;
  parameter Real displacement(unit="m3/rad") = 1e-6;
  parameter Real compliance(unit="m3/Pa") = 1e-11;
  parameter Real supplyPressure(unit="Pa") = 2e6;
  parameter Real refillTime(unit="s") = 0.2;
equation
  der(pressure) = (supplyPressure - pressure) / refillTime
                - (liftValve * area * rodSpeed + turnValve * displacement * shaftSpeed) / compliance;
  rodForce = liftValve * area * pressure - 10 * rodPosition - 0.1 * rodSpeed;
  shaftTorque = turnValve * displacement * pressure - 0.002 * shaftSpeed;
end SharedHydraulicDrive;
