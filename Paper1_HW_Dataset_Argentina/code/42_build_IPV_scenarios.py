"""
42_build_IPV_scenarios.py
=========================
Post-processes building_IPV_base.idf (OpenStudio→E+ translation of
proto1_v3-ajusteclima.osm, Casa IPV — Junín, Mendoza) to produce two
simulation-ready IDF files for EnergyPlus 25.2:

    building_IPV_passive.idf  — Scenario A: free-running + natural night
                                 ventilation (5 ACH, 21:00–07:00)
    building_IPV_cooled.idf   — Scenario B: mechanical cooling at 26 °C
                                 (ZoneHVAC:IdealLoadsAirSystem, Dormi + Estar)

Zones in the building:
    Dormi     25.3 m²  bedroom     loads + HVAC applied
    Estar     21.2 m²  living room loads + HVAC applied
    Bano       6.3 m²  bathroom    lights + infiltration only
    Cielorraso 43.8 m² roof buffer  no loads, no HVAC

Changes from base IDF:
  - Remove existing 2 ACH ZoneInfiltration objects (Infiltraciones d2 / n2)
  - Add People  2 persons/zone  (Dormi, Estar)
  - Add Lights  4 W/m²          (Dormi, Estar, Bano)
  - Add ElectricEquipment 3 W/m² (Dormi, Estar)
  - Add ZoneInfiltration 0.5 ACH  (Dormi, Estar, Bano)
  - Add schedules, metrics outputs

References (embedded in object comments):
  - Infiltration 0.5 ACH: IRAM 11659-2:2007; EN 15242; typical Argentine masonry
  - People 2/zone: INDEC (2022) avg 2.4 persons/dwelling ≈ 2 per habitable zone
  - Lights 4 W/m²: IDAE (2011); ASHRAE 90.1-2019; Filippin & Flores Larsen (2012)
  - Equipment 3 W/m²: IRAM 11659-2:2007; Filippin & Flores Larsen (2012)
  - Activity 130 W: ASHRAE 55-2020 Table B1 (sedentary/light residential)
  - 26 °C setpoint: ASHRAE 55-2020 Cat B; EN 16798-1 Cat II TOR = 26 °C

Usage:
    python code/42_build_IPV_scenarios.py
    python code/43_run_IPV_batch.py   <- run simulations next
"""
from __future__ import annotations
import re
from pathlib import Path

SIMDIR = Path(__file__).resolve().parents[1] / "data" / "simulation"
BASE   = SIMDIR / "building_IPV_base.idf"
OUT_A  = SIMDIR / "building_IPV_passive.idf"
OUT_B  = SIMDIR / "building_IPV_cooled.idf"

# ── Regex patterns to remove the two existing infiltration blocks ─────────────
# Each object is uniquely anchored by its unique name (Infiltraciones d2 / n2).
# re.DOTALL so '.' matches newlines; non-greedy so we stop at the first ';'.
_INFIL_D2 = re.compile(
    r"ZoneInfiltration:DesignFlowRate,\s*\n\s*Infiltraciones d2,.*?;[^\n]*\n",
    re.DOTALL | re.IGNORECASE,
)
_INFIL_N2 = re.compile(
    r"ZoneInfiltration:DesignFlowRate,\s*\n\s*Infiltraciones n2,.*?;[^\n]*\n",
    re.DOTALL | re.IGNORECASE,
)

# ── Common additions (schedules + loads + infiltration + extra outputs) ────────
# NOTE: the base IDF already contains:
#   Output:Variable *, Site Outdoor Air Drybulb Temperature, Hourly
#   Output:Variable *, Zone Air Temperature, Hourly
#   OutputControl:Table:Style, HTML
#   Output:VariableDictionary, IDF
#   Output:Table:SummaryReports, AllSummary
#   Output:SQLite, SimpleAndTabular
# We do NOT repeat those here to avoid duplicate output columns.
COMMON = """\

! ============================================================
! ADDED BY 42_build_IPV_scenarios.py
! Casa IPV — Junin, Mendoza — multi-zone residential simulation
! ============================================================

! ── Schedules ────────────────────────────────────────────────────────────────
! OccupancySch: always 1 (conservative worst-case for heat stress; consistent
! across all EPW categories to isolate climate signal — CIBSE TM59 §4.3)
Schedule:Constant,
  OccupancySch,                           !- Name
  Fractional,                             !- Schedule Type Limits Name (exists in base)
  1.0;                                    !- Hourly Value

! Activity level 130 W/person — ASHRAE 55-2020 Table B1 (sedentary/light)
Schedule:Constant,
  ActivitySch,                            !- Name
  ActivityLevel,                          !- Schedule Type Limits Name (exists in base)
  130.0;                                  !- Hourly Value (W/person)

! Night ventilation window: ON from 21:00 to 07:00 (IEA EBC Annex 62;
! CIBSE TM52 §5; Givoni 1992 — passive cooling for semi-arid climates)
Schedule:Compact,
  NightVentSch,                           !- Name
  Fractional,                             !- Schedule Type Limits Name
  Through: 12/31, For: AllDays,
    Until:  7:00,  1.0,
    Until: 21:00,  0.0,
    Until: 24:00,  1.0;

! Cooling setpoint 26 °C — ASHRAE 55-2020 Category B upper limit;
! EN 16798-1:2019 Category II TOR = 26 °C; ISO 7730 PMV ≤ +0.5
! (Decreto 140/2007 sets MINIMUM 24 °C for PUBLIC buildings only;
!  for residential simulation the UPPER comfort bound 26 °C applies)
Schedule:Compact,
  CoolSetpointSch,                        !- Name
  Any Number,                             !- Schedule Type Limits Name (exists in base)
  Through: 12/31, For: AllDays, Until: 24:00, 26.0;

! Heating setpoint 18 °C — prevents freeze; not active during summer events
Schedule:Compact,
  HeatSetpointSch,                        !- Name
  Any Number,
  Through: 12/31, For: AllDays, Until: 24:00, 18.0;

! Control type 4 = ThermostatSetpoint:DualSetpoint (used by ZoneControl:Thermostat)
Schedule:Constant,
  DualSetpoint4,                          !- Name
  Any Number,
  4.0;

! ── People ───────────────────────────────────────────────────────────────────
! 2 persons/zone — INDEC (2022): avg 2.4 persons/dwelling ≈ 2 per habitable zone
! E+ 25.2 field order: Name, Zone, OccSch, Method, Count, Ppl/Area, Area/Ppl,
!                      FracRad, SensHeat, ActivitySch (required in E+ 25.2)
People,
  Dormi People,                           !- Name
  Dormi,                                  !- Zone or ZoneList or Space or SpaceList Name
  OccupancySch,                           !- Number of People Schedule Name
  People,                                 !- Number of People Calculation Method
  2,                                      !- Number of People {people}
  ,                                       !- People per Floor Area {person/m2}
  ,                                       !- Floor Area per Person {m2/person}
  0.3,                                    !- Fraction Radiant
  ,                                       !- Sensible Heat Fraction
  ActivitySch;                            !- Activity Level Schedule Name (required)

People,
  Estar People,                           !- Name
  Estar,                                  !- Zone or ZoneList or Space or SpaceList Name
  OccupancySch,                           !- Number of People Schedule Name
  People,                                 !- Number of People Calculation Method
  2,                                      !- Number of People {people}
  ,                                       !- People per Floor Area {person/m2}
  ,                                       !- Floor Area per Person {m2/person}
  0.3,                                    !- Fraction Radiant
  ,                                       !- Sensible Heat Fraction
  ActivitySch;                            !- Activity Level Schedule Name (required)

! ── Lights ───────────────────────────────────────────────────────────────────
! 4 W/m² — IDAE (2011) Guia Tecnica Iluminacion; ASHRAE 90.1-2019 residential;
! Filippin & Flores Larsen (2012) medicion in-situ viviendas NOA-Patagonia
! Field order: Name, Zone, Sch, Method, Level, W/Area, W/Ppl, RetAir, FracRad,
!              FracVis, FracReplaceable
Lights,
  Dormi Lights,                           !- Name
  Dormi,                                  !- Zone or ZoneList or Space or SpaceList Name
  OccupancySch,                           !- Schedule Name
  Watts/Area,                             !- Design Level Calculation Method
  ,                                       !- Lighting Level {W}
  4.0,                                    !- Watts per Zone Floor Area {W/m2}
  ,                                       !- Watts per Person {W/person}
  0.0,                                    !- Return Air Fraction
  0.59,                                   !- Fraction Radiant
  0.0,                                    !- Fraction Visible
  1.0;                                    !- Fraction Replaceable

Lights,
  Estar Lights,                           !- Name
  Estar,                                  !- Zone or ZoneList or Space or SpaceList Name
  OccupancySch,                           !- Schedule Name
  Watts/Area,
  ,
  4.0,
  ,
  0.0,
  0.59,
  0.0,
  1.0;

Lights,
  Bano Lights,                            !- Name
  Bano,                                   !- Zone or ZoneList or Space or SpaceList Name
  OccupancySch,                           !- Schedule Name
  Watts/Area,
  ,
  4.0,
  ,
  0.0,
  0.59,
  0.0,
  1.0;

! ── ElectricEquipment ────────────────────────────────────────────────────────
! 3 W/m² — IRAM 11659-2:2007 Tabla A2; Filippin & Flores Larsen (2012)
! Field order: Name, Zone, Sch, Method, Level, W/Area, W/Ppl, FracLat, FracRad, FracLost
ElectricEquipment,
  Dormi Equip,                            !- Name
  Dormi,                                  !- Zone or ZoneList or Space or SpaceList Name
  OccupancySch,                           !- Schedule Name
  Watts/Area,                             !- Design Level Calculation Method
  ,                                       !- Design Level {W}
  3.0,                                    !- Watts per Zone Floor Area {W/m2}
  ,                                       !- Watts per Person {W/person}
  0.0,                                    !- Fraction Latent
  0.5,                                    !- Fraction Radiant
  0.0;                                    !- Fraction Lost

ElectricEquipment,
  Estar Equip,                            !- Name
  Estar,                                  !- Zone or ZoneList or Space or SpaceList Name
  OccupancySch,
  Watts/Area,
  ,
  3.0,
  ,
  0.0,
  0.5,
  0.0;

! ── Infiltration (0.5 ACH, constant) ─────────────────────────────────────────
! Replaces the 2 ACH Infiltraciones d2/n2 objects removed above.
! 0.5 ACH: IRAM 11659-2:2007 Tabla 1 (Clase 2 — mamposteria con revoque);
!          EN 15242:2007 Tabla 2 (default residential); Feijoo et al. 2020
! Schedule "Always On Continuous" (Fractional = 1.0) already in base IDF.
! Field order: Name, Zone, Sch, Method, blank×3, ACH, C1, C2, C3, C4
ZoneInfiltration:DesignFlowRate,
  Dormi Infil,                            !- Name
  Dormi,                                  !- Zone or ZoneList or Space or SpaceList Name
  Always On Continuous,                   !- Schedule Name
  AirChanges/Hour,                        !- Design Flow Rate Calculation Method
  ,                                       !- Design Flow Rate {m3/s}
  ,                                       !- Flow Rate per Floor Area {m3/s-m2}
  ,                                       !- Flow Rate per Exterior Surface Area {m3/s-m2}
  0.5,                                    !- Air Changes per Hour {1/hr}
  1.0,                                    !- Constant Term Coefficient
  0.0,                                    !- Temperature Term Coefficient
  0.0,                                    !- Velocity Term Coefficient
  0.0;                                    !- Velocity Squared Term Coefficient

ZoneInfiltration:DesignFlowRate,
  Estar Infil,                            !- Name
  Estar,                                  !- Zone or ZoneList or Space or SpaceList Name
  Always On Continuous,
  AirChanges/Hour,
  ,
  ,
  ,
  0.5,
  1.0,
  0.0,
  0.0,
  0.0;

ZoneInfiltration:DesignFlowRate,
  Bano Infil,                             !- Name
  Bano,                                   !- Zone or ZoneList or Space or SpaceList Name
  Always On Continuous,
  AirChanges/Hour,
  ,
  ,
  ,
  0.5,
  1.0,
  0.0,
  0.0,
  0.0;

! ── Additional Output Variables ──────────────────────────────────────────────
! (Site Outdoor Drybulb and Zone Air Temperature already in base IDF)
Output:Variable, *, Site Outdoor Air Relative Humidity, Hourly;
Output:Variable, Dormi, Zone Mean Radiant Temperature, Hourly;
Output:Variable, Estar, Zone Mean Radiant Temperature, Hourly;
Output:Variable, Dormi, Zone Operative Temperature, Hourly;
Output:Variable, Estar, Zone Operative Temperature, Hourly;
"""

# ── Scenario A: passive + natural night ventilation 5 ACH ────────────────────
SCENARIO_A = """\

! ── SCENARIO A: Free-running + Natural Night Ventilation (5 ACH, 21:00-07:00) -
! Justification: IEA EBC Annex 62 (Heiselberg 2018); CIBSE TM59 (2017) §4.2;
!   Artmann et al. (2008) 5 ACH as realistic limit for natural cross-vent;
!   Givoni (1992) passive cooling for Mediterranean and semi-arid climates.
! Field order: Name, Zone, Sch, Method, blank×3, ACH, VentType
ZoneVentilation:DesignFlowRate,
  Dormi NightVent,                        !- Name
  Dormi,                                  !- Zone or ZoneList or Space or SpaceList Name
  NightVentSch,                           !- Schedule Name
  AirChanges/Hour,                        !- Design Flow Rate Calculation Method
  ,                                       !- Design Flow Rate {m3/s}
  ,                                       !- Flow Rate per Floor Area {m3/s-m2}
  ,                                       !- Flow Rate per Exterior Surface Area {m3/s-m2}
  5.0,                                    !- Air Changes per Hour {1/hr}
  Natural;                                !- Ventilation Type

ZoneVentilation:DesignFlowRate,
  Estar NightVent,                        !- Name
  Estar,                                  !- Zone or ZoneList or Space or SpaceList Name
  NightVentSch,                           !- Schedule Name
  AirChanges/Hour,
  ,
  ,
  ,
  5.0,
  Natural;

! Ventilation flow rate output (diagnostic)
Output:Variable, Dormi, Zone Ventilation Current Density Volume Flow Rate, Hourly;
Output:Variable, Estar, Zone Ventilation Current Density Volume Flow Rate, Hourly;
"""

# ── Scenario B: mechanical cooling at 26 °C (Dormi + Estar via IdealLoads) ───
SCENARIO_B = """\

! ── SCENARIO B: Mechanical Cooling via IdealLoads at 26 °C ───────────────────
! Justification: ASHRAE 55-2020 Category B upper operative temperature 26 °C;
!   EN 16798-1:2019 Category II TOR = 26 °C; ISO 7730:2005 Cat B PMV ≤ +0.5;
!   Decreto 140/2007 sets MINIMUM 24 °C for PUBLIC buildings (anti-overcooling);
!   for residential simulation the UPPER comfort limit 26 °C is the setpoint.
! IdealLoads energy output requires DisplayAdvancedReportVariables.
Output:Diagnostics, DisplayAdvancedReportVariables;

! ─── DORMI ZONE ──────────────────────────────────────────────────────────────
ThermostatSetpoint:DualSetpoint,
  Dormi DualSetpoint,                     !- Name
  HeatSetpointSch,                        !- Heating Setpoint Temperature Schedule Name
  CoolSetpointSch;                        !- Cooling Setpoint Temperature Schedule Name

ZoneControl:Thermostat,
  Dormi Thermostat,                       !- Name
  Dormi,                                  !- Zone Name
  DualSetpoint4,                          !- Control Type Schedule Name (4=DualSetpoint)
  ThermostatSetpoint:DualSetpoint,        !- Control Object Type
  Dormi DualSetpoint;                     !- Control Name

ZoneHVAC:IdealLoadsAirSystem,
  Dormi IdealLoads,                       !- Name
  ,                                       !- Availability Schedule (blank = always on)
  Dormi SupplyAir,                        !- Zone Supply Air Node Name
  ,                                       !- Zone Exhaust Air Node Name
  ,                                       !- System Inlet Air Node Name
  50,                                     !- Maximum Heating Supply Air Temperature {C}
  14,                                     !- Minimum Cooling Supply Air Temperature {C}
  0.015,                                  !- Maximum Heating Supply Air Humidity Ratio {kg/kg}
  0.009,                                  !- Minimum Cooling Supply Air Humidity Ratio {kg/kg}
  NoLimit,                                !- Heating Limit
  ,                                       !- Maximum Heating Air Flow Rate {m3/s}
  ,                                       !- Maximum Heating Capacity {W}
  NoLimit,                                !- Cooling Limit
  ,                                       !- Maximum Cooling Air Flow Rate {m3/s}
  ,                                       !- Maximum Cooling Capacity {W}
  ,                                       !- Heating Availability Schedule Name
  Always On Continuous,                   !- Cooling Availability Schedule Name
  ConstantSensibleHeatRatio,              !- Dehumidification Control Type
  0.70,                                   !- Cooling Sensible Heat Ratio (for ConstantSHR)
  None,                                   !- Humidification Control Type
  ,                                       !- Design Specification Outdoor Air Object Name
  ,                                       !- Outdoor Air Inlet Node Name
  None,                                   !- Demand Controlled Ventilation Type
  NoEconomizer,                           !- Outdoor Air Economizer Type
  None,                                   !- Heat Recovery Type
  ,                                       !- Sensible Heat Recovery Effectiveness
  ;                                       !- Latent Heat Recovery Effectiveness

ZoneHVAC:EquipmentList,
  Dormi EqList,                           !- Name
  SequentialLoad,                         !- Load Distribution Scheme
  ZoneHVAC:IdealLoadsAirSystem,           !- Zone Equipment Object Type 1
  Dormi IdealLoads,                       !- Zone Equipment Name 1
  1,                                      !- Zone Equipment Cooling Sequence 1
  1,                                      !- Zone Equipment Heating or No-Load Sequence 1
  ,                                       !- Zone Equipment Sequential Cooling Fraction Sch 1
  ;                                       !- Zone Equipment Sequential Heating Fraction Sch 1

ZoneHVAC:EquipmentConnections,
  Dormi,                                  !- Zone Name
  Dormi EqList,                           !- Zone Conditioning Equipment List Name
  Dormi SupplyAir,                        !- Zone Air Inlet Node or NodeList Name
  ,                                       !- Zone Air Exhaust Node or NodeList Name
  Dormi Air Node,                         !- Zone Air Node Name
  Dormi Return Air;                       !- Zone Return Air Node or NodeList Name

! ─── ESTAR ZONE ──────────────────────────────────────────────────────────────
ThermostatSetpoint:DualSetpoint,
  Estar DualSetpoint,                     !- Name
  HeatSetpointSch,
  CoolSetpointSch;

ZoneControl:Thermostat,
  Estar Thermostat,                       !- Name
  Estar,                                  !- Zone Name
  DualSetpoint4,
  ThermostatSetpoint:DualSetpoint,
  Estar DualSetpoint;

ZoneHVAC:IdealLoadsAirSystem,
  Estar IdealLoads,                       !- Name
  ,
  Estar SupplyAir,                        !- Zone Supply Air Node Name
  ,
  ,
  50,
  14,
  0.015,
  0.009,
  NoLimit,
  ,
  ,
  NoLimit,
  ,
  ,
  ,
  Always On Continuous,                   !- Cooling Availability Schedule Name
  ConstantSensibleHeatRatio,
  0.70,
  None,
  ,
  ,
  None,
  NoEconomizer,
  None,
  ,
  ;

ZoneHVAC:EquipmentList,
  Estar EqList,                           !- Name
  SequentialLoad,
  ZoneHVAC:IdealLoadsAirSystem,
  Estar IdealLoads,
  1,
  1,
  ,
  ;

ZoneHVAC:EquipmentConnections,
  Estar,                                  !- Zone Name
  Estar EqList,                           !- Zone Conditioning Equipment List Name
  Estar SupplyAir,                        !- Zone Air Inlet Node or NodeList Name
  ,
  Estar Air Node,                         !- Zone Air Node Name
  Estar Return Air;                       !- Zone Return Air Node or NodeList Name

! Cooling energy outputs (require DisplayAdvancedReportVariables above)
Output:Variable, *, Zone Ideal Loads Supply Air Total Cooling Energy, Hourly;
Output:Variable, *, Zone Ideal Loads Zone Total Cooling Energy, Hourly;
"""


def remove_infil_objects(text: str) -> str:
    """Remove the two existing 2-ACH infiltration objects from the base IDF."""
    n_before = text.count("ZoneInfiltration:DesignFlowRate,")
    text = _INFIL_D2.sub("", text)
    text = _INFIL_N2.sub("", text)
    n_after = text.count("ZoneInfiltration:DesignFlowRate,")
    removed = n_before - n_after
    print(f"  Infiltration objects removed: {removed} (expected 2)")
    if removed != 2:
        print("  WARNING: did not remove exactly 2 objects — check regex patterns")
    return text


def main() -> None:
    if not BASE.exists():
        raise FileNotFoundError(f"Base IDF not found: {BASE}")

    print(f"Reading {BASE.name} ...")
    base_text = BASE.read_text(encoding="utf-8")
    line_count = base_text.count("\n")
    print(f"  Lines in base IDF: {line_count}")

    # Remove old infiltration
    clean = remove_infil_objects(base_text)

    # ── Scenario A: passive + night vent ─────────────────────────────────────
    idf_a = clean + COMMON + SCENARIO_A
    OUT_A.write_text(idf_a, encoding="utf-8")
    kb_a = OUT_A.stat().st_size / 1024
    print(f"\n  Scenario A saved: {OUT_A.name}  ({kb_a:.0f} KB)")

    # ── Scenario B: mechanical cooling ───────────────────────────────────────
    idf_b = clean + COMMON + SCENARIO_B
    OUT_B.write_text(idf_b, encoding="utf-8")
    kb_b = OUT_B.stat().st_size / 1024
    print(f"  Scenario B saved: {OUT_B.name}  ({kb_b:.0f} KB)")

    print("\nDone.  Next step: python code/43_run_IPV_batch.py")


if __name__ == "__main__":
    main()
