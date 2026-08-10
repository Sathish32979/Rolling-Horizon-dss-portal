import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
import hashlib
import random
import time
import json
from datetime import datetime, timedelta

# ==============================================================================
# 1. Data Models
# ==============================================================================
@dataclass
class Nurse:
    id: str
    name: str
    skill_level: int  # 1-5
    max_hours_week: float
    min_hours_week: float
    contract_type: str  # "full_time", "part_time", "casual"
    preferred_shift_types: List[str] = field(default_factory=lambda: ["day"])
    fairness_score: float = 0.0
    consecutive_shifts: int = 0
    is_absent: bool = False
    absence_reason: Optional[str] = None
    weekly_hours: float = 0.0

@dataclass
class Shift:
    day: int
    shift_type: str  # "day", "evening", "night"
    start_hour: int
    end_hour: int
    required_skill_level: int
    required_nurses: int
    demand_fuzziness: float = 0.0
    is_repaired: bool = False
    repair_reason: Optional[str] = None
    repair_timestamp: Optional[datetime] = None
    manual_override: bool = False

    def __post_init__(self):
        if self.shift_type == "day":
            self._hours = 8.0
        elif self.shift_type == "evening":
            self._hours = 8.0
        elif self.shift_type == "night":
            self._hours = 8.0
        else:
            self._hours = 0.0

    @property
    def hours(self) -> float:
        return self._hours

@dataclass
class DemandScenario:
    name: str
    base_demand: Dict[Tuple[int, str], int]
    probability: float
    is_hidden: bool = False

@dataclass
class ScheduleEntry:
    nurse_id: str
    day: int
    shift_type: str
    hours: float
    is_repaired: bool = False
    repair_reason: Optional[str] = None
    repair_latency_ms: Optional[float] = None
    original_shift: Optional[str] = None
    manual_override: bool = False

# ==============================================================================
# 2. Optimization Engine
# ==============================================================================
class NurseRosteringEngine:
    def __init__(self, nurses: List[Nurse], horizon: int = 14):
        self.nurses = {n.id: n for n in nurses}
        self.horizon = horizon
        self.schedule: Dict[str, List[Optional[Shift]]] = {nid: [None] * horizon for nid in self.nurses}
        self.fairness_history: List[Dict[str, float]] = []
        self.repair_log: List[Dict] = []
        self.demand_history: List[Dict] = []
        self.absence_log: List[Dict] = []
        self.performance_metrics: Dict[str, Any] = {}
        self.scenario_feasibility: Dict[str, bool] = {}
        self.disruption_cost: float = 0.0
        self.repair_latencies: List[float] = []
        
    def generate_demand(self, day: int, base_multiplier: float = 1.0, uncertainty: float = 0.2) -> Dict[str, Any]:
        day_of_week = day % 7
        base = {
            "day": max(1, int(8 * base_multiplier * (1 + 0.3 * np.sin(day_of_week / 7 * 2 * np.pi)))),
            "evening": max(1, int(5 * base_multiplier * (1 + 0.2 * np.cos(day_of_week / 7 * 2 * np.pi)))),
            "night": max(1, int(3 * base_multiplier))
        }
        
        if uncertainty > 0:
            for shift_type in base:
                noise = random.uniform(-uncertainty, uncertainty)
                base[shift_type] = max(1, int(base[shift_type] * (1 + noise)))
        
        return base
    
    def generate_demand_scenarios(self, horizon: int, base_demand: Dict[str, int], num_scenarios: int = 3) -> List[DemandScenario]:
        scenarios = []
        for i in range(num_scenarios):
            scenario_demand = {}
            for (day, shift), count in base_demand.items():
                noise = random.uniform(-0.3, 0.3)
                scenario_demand[(day, shift)] = max(1, int(count * (1 + noise)))
            
            is_hidden = i > 0  # First scenario is known, others are hidden
            
            scenarios.append(DemandScenario(
                name=f"Scenario_{i+1}",
                base_demand=scenario_demand,
                probability=1.0 / num_scenarios,
                is_hidden=is_hidden
            ))
        return scenarios
    
    def simulate_absences(self, absence_rate: float = 0.05) -> List[Dict]:
        absences = []
        for day in range(self.horizon):
            for nid, nurse in self.nurses.items():
                if random.random() < absence_rate and not nurse.is_absent:
                    nurse.is_absent = True
                    nurse.absence_reason = random.choice(["sick_leave", "family_emergency", "personal_leave"])
                    absences.append({
                        "nurse_id": nid,
                        "day": day,
                        "reason": nurse.absence_reason,
                        "timestamp": datetime.now()
                    })
                    self.absence_log.append({
                        "nurse_id": nid,
                        "day": day,
                        "reason": nurse.absence_reason
                    })
        return absences
    
    def compute_fairness_metrics(self, day: int) -> Dict[str, float]:
        hours_worked = {}
        for nid in self.nurses:
            total = sum(s.hours for s in self.schedule[nid][:day+1] if s)
            hours_worked[nid] = total
        
        values = list(hours_worked.values())
        mean_hours = np.mean(values) if values else 0
        std_hours = np.std(values) if values else 0
        min_hours = min(values) if values else 0
        max_hours = max(values) if values else 0
        
        fairness = {
            "mean": mean_hours,
            "std": std_hours,
            "gini": self._gini_coefficient(values),
            "range": max_hours - min_hours,
            "underworked": sum(1 for h in values if h < mean_hours - std_hours),
            "overworked": sum(1 for h in values if h > mean_hours + std_hours),
            "fairness_score": max(0, 100 - (std_hours / max(mean_hours, 1)) * 100)
        }
        return fairness
    
    def _gini_coefficient(self, values: List[float]) -> float:
        if not values or len(values) < 2:
            return 0.0
        sorted_vals = np.sort(values)
        n = len(sorted_vals)
        cumsum = np.cumsum(sorted_vals)
        return (2 * np.sum((np.arange(1, n+1) * sorted_vals))) / (n * cumsum[-1]) - (n + 1) / n
    
    def assign_shift(self, nurse_id: str, day: int, shift: Shift, reason: str = "planned") -> Tuple[bool, str]:
        if day >= self.horizon:
            return False, "horizon_exceeded"
            
        nurse = self.nurses[nurse_id]
        
        if nurse.skill_level < shift.required_skill_level:
            return False, "insufficient_skill"
            
        if nurse.is_absent:
            return False, "nurse_absent"
            
        current_shift = self.schedule[nurse_id][day]
        if current_shift is not None:
            return False, "already_assigned"
            
        consecutive = sum(1 for s in self.schedule[nurse_id][max(0, day-2):day] if s)
        if consecutive >= 5:
            return False, "consecutive_limit"
            
        self.schedule[nurse_id][day] = shift
        return True, "assigned"
    
    def repair_schedule(self, day: int, new_demand: Dict[str, int], reason: str = "demand_update") -> List[Dict]:
        repairs = []
        start_time = time.perf_counter()
        
        for shift_type, required in new_demand.items():
            assigned = sum(1 for nid in self.nurses 
                          if self.schedule[nid][day] and 
                          self.schedule[nid][day].shift_type == shift_type)
            shortfall = required - assigned
            
            if shortfall > 0:
                candidates = []
                for nid, nurse in self.nurses.items():
                    if self.schedule[nid][day] is None and not nurse.is_absent:
                        candidates.append((nid, nurse.fairness_score))
                
                candidates.sort(key=lambda x: x[1], reverse=True)
                
                for nid, _ in candidates[:shortfall]:
                    shift = Shift(
                        day=day,
                        shift_type=shift_type,
                        start_hour=8 if shift_type == "day" else (14 if shift_type == "evening" else 22),
                        end_hour=16 if shift_type == "day" else (22 if shift_type == "evening" else 6),
                        required_skill_level=2,
                        required_nurses=1,
                        demand_fuzziness=new_demand.get("uncertainty", 0.0)
                    )
                    success, assign_reason = self.assign_shift(nid, day, shift, reason=f"repair_{reason}")
                    if success:
                        repair_latency = (time.perf_counter() - start_time) * 1000
                        self.repair_latencies.append(repair_latency)
                        repairs.append({
                            "nurse_id": nid,
                            "day": day,
                            "shift": shift_type,
                            "reason": reason,
                            "latency_ms": repair_latency,
                            "explanation": f"Added to meet demand shortfall of {shortfall} nurses for {shift_type} shift"
                        })
        
        self.repair_log.extend(repairs)
        self.disruption_cost += len(repairs) * 0.5  # Cost per repair
        return repairs
    
    def handle_absence(self, day: int, nurse_id: str) -> List[Dict]:
        repairs = []
        nurse = self.nurses[nurse_id]
        
        if not nurse.is_absent or self.schedule[nurse_id][day] is None:
            return repairs
            
        original_shift = self.schedule[nurse_id][day]
        self.schedule[nurse_id][day] = None
        
        shift_type = original_shift.shift_type
        required_skill = original_shift.required_skill_level
        
        candidates = []
        for nid, n in self.nurses.items():
            if nid != nurse_id and not n.is_absent:
                if n.skill_level >= required_skill:
                    candidates.append((nid, n.fairness_score))
        
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        for nid, _ in candidates[:1]:
            new_shift = Shift(
                day=day,
                shift_type=shift_type,
                start_hour=original_shift.start_hour,
                end_hour=original_shift.end_hour,
                required_skill_level=required_skill,
                required_nurses=1,
                is_repaired=True,
                repair_reason=f"absence_coverage_{nurse_id}",
                repair_timestamp=datetime.now()
            )
            success, _ = self.assign_shift(nid, day, new_shift)
            if success:
                repairs.append({
                    "nurse_id": nid,
                    "day": day,
                    "shift": shift_type,
                    "reason": f"absence_coverage_{nurse_id}",
                    "explanation": f"Replaced absent nurse {nurse_id} ({nurse.name}) due to {nurse.absence_reason}"
                })
        
        self.repair_log.extend(repairs)
        self.disruption_cost += len(repairs) * 1.0  # Absence coverage is more expensive
        return repairs
    
    def rolling_horizon_optimize(self, days_to_plan: int = 7, uncertainty: float = 0.2, 
                                 absence_rate: float = 0.05, optimization_objective: str = "balanced") -> Dict:
        results = {
            "repairs": [],
            "absences": [],
            "fairness_snapshots": [],
            "scenario_feasibility": {},
            "disruption_cost": 0.0,
            "avg_repair_latency": 0.0
        }
        
        # Simulate absences at start
        absences = self.simulate_absences(absence_rate)
        results["absences"] = absences
        
        for current_day in range(self.horizon):
            demand = self.generate_demand(current_day, uncertainty=uncertainty)
            self.demand_history.append({"day": current_day, "demand": demand})
            
            for shift_type, required_count in demand.items():
                required_skill = 3 if shift_type == "night" else 2
                shift = Shift(
                    day=current_day,
                    shift_type=shift_type,
                    start_hour=8 if shift_type == "day" else (14 if shift_type == "evening" else 22),
                    end_hour=16 if shift_type == "day" else (22 if shift_type == "evening" else 6),
                    required_skill_level=required_skill,
                    required_nurses=required_count,
                    demand_fuzziness=uncertainty
                )
                
                assigned = 0
                if optimization_objective == "fairness":
                    sorted_nurses = sorted(self.nurses.values(), key=lambda n: n.fairness_score)
                elif optimization_objective == "skill_priority":
                    sorted_nurses = sorted(self.nurses.values(), key=lambda n: -n.skill_level)
                else:  # balanced
                    sorted_nurses = sorted(self.nurses.values(), 
                                          key=lambda n: (n.fairness_score * 0.5 + n.skill_level * 0.1 + n.weekly_hours * 0.01))
                
                for nurse in sorted_nurses:
                    if assigned >= required_count:
                        break
                    if nurse.skill_level >= required_skill and not nurse.is_absent:
                        success, _ = self.assign_shift(nurse.id, current_day, shift)
                        if success:
                            assigned += 1
                            nurse.weekly_hours += shift.hours if hasattr(shift, 'hours') else 8
            
            # Handle absences for this day
            for absence in absences:
                if absence["day"] == current_day:
                    repairs = self.handle_absence(current_day, absence["nurse_id"])
                    results["repairs"].extend(repairs)
            
            # Periodic demand update and repair
            if current_day > 0 and current_day % 3 == 0:
                updated_demand = self.generate_demand(current_day, uncertainty=uncertainty * 1.5)
                repairs = self.repair_schedule(current_day, updated_demand, reason="uncertainty_update")
                results["repairs"].extend(repairs)
            
            fairness = self.compute_fairness_metrics(current_day)
            self.fairness_history.append(fairness)
            results["fairness_snapshots"].append(fairness)
        
        # Evaluate scenarios
        self._evaluate_scenarios()
        results["scenario_feasibility"] = self.scenario_feasibility
        results["disruption_cost"] = self.disruption_cost
        results["avg_repair_latency"] = np.mean(self.repair_latencies) if self.repair_latencies else 0.0
        
        return results
    
    def _evaluate_scenarios(self):
        base_demand = {}
        for entry in self.demand_history:
            day = entry["day"]
            for shift_type, count in entry["demand"].items():
                base_demand[(day, shift_type)] = count
        
        for scenario_idx in range(3):
            feasible = True
            scenario_demand = {}
            for (day, shift), count in base_demand.items():
                noise = random.uniform(-0.3, 0.3)
                scenario_demand[(day, shift)] = max(1, int(count * (1 + noise)))
            
            for day in range(self.horizon):
                for shift_type in ["day", "evening", "night"]:
                    required = scenario_demand.get((day, shift_type), 1)
                    assigned = sum(1 for nid in self.nurses 
                                  if self.schedule[nid][day] and 
                                  self.schedule[nid][day].shift_type == shift_type and
                                  not self.nurses[nid].is_absent)
                    if assigned < required:
                        feasible = False
                        break
            
            self.scenario_feasibility[f"Scenario_{scenario_idx+1}"] = feasible
    
    def update_nurse_name(self, nurse_id: str, new_name: str) -> Tuple[bool, str]:
        if nurse_id not in self.nurses:
            return False, "nurse_not_found"
        if not new_name or not new_name.strip():
            return False, "invalid_name"
        self.nurses[nurse_id].name = new_name.strip()
        return True, "name_updated"

    def apply_manual_override(self, nurse_id: str, day: int, shift_type: Optional[str]) -> Tuple[bool, str]:
        if day >= self.horizon or nurse_id not in self.nurses:
            return False, "invalid_input"
        
        nurse = self.nurses[nurse_id]
        
        if shift_type is None:
            if self.schedule[nurse_id][day] is not None:
                self.schedule[nurse_id][day] = None
                return True, "removed_shift"
            return False, "no_shift_to_remove"
        
        shift = Shift(
            day=day,
            shift_type=shift_type,
            start_hour=8 if shift_type == "day" else (14 if shift_type == "evening" else 22),
            end_hour=16 if shift_type == "day" else (22 if shift_type == "evening" else 6),
            required_skill_level=nurse.skill_level,
            required_nurses=1
        )
        
        success, reason = self.assign_shift(nurse_id, day, shift, reason="manual_override")
        if success:
            self.schedule[nurse_id][day].manual_override = True
            return True, f"assigned_{reason}"
        return False, reason
    
    def get_schedule_dataframe(self) -> pd.DataFrame:
        rows = []
        for day in range(self.horizon):
            for nid, nurse in self.nurses.items():
                shift = self.schedule[nid][day]
                rows.append({
                    "Day": day + 1,
                    "Nurse ID": nid,
                    "Nurse Name": nurse.name,
                    "Skill Level": nurse.skill_level,
                    "Contract": nurse.contract_type,
                    "Is Absent": "Yes" if nurse.is_absent else "No",
                    "Shift": shift.shift_type if shift else "Off",
                    "Hours": shift.hours if shift else 0,
                    "Repaired": "Yes" if shift and shift.is_repaired else "No",
                    "Manual Override": "Yes" if shift and getattr(shift, 'manual_override', False) else "No",
                    "Repair Reason": shift.repair_reason if shift and shift.repair_reason else ""
                })
        return pd.DataFrame(rows)
    
    def get_fairness_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.fairness_history)
    
    def get_performance_summary(self) -> Dict[str, Any]:
        if not self.fairness_history:
            return {}
        
        fairness_df = self.get_fairness_dataframe()
        
        return {
            "feasibility_score": self._compute_feasibility_score(),
            "fairness_disparity": fairness_df["std"].mean() if "std" in fairness_df.columns else 0,
            "disruption_cost": self.disruption_cost,
            "avg_repair_latency_ms": np.mean(self.repair_latencies) if self.repair_latencies else 0,
            "scenario_feasibility_rate": sum(1 for v in self.scenario_feasibility.values() if v) / max(len(self.scenario_feasibility), 1),
            "total_repairs": len(self.repair_log),
            "total_absences": len(self.absence_log),
            "gini_mean": fairness_df["gini"].mean() if "gini" in fairness_df.columns else 0,
            "underworked_total": fairness_df["underworked"].sum() if "underworked" in fairness_df.columns else 0,
            "overworked_total": fairness_df["overworked"].sum() if "overworked" in fairness_df.columns else 0
        }
    
    def _compute_feasibility_score(self) -> float:
        total_slots = self.horizon * len(self.nurses) * 3
        filled_slots = sum(1 for nid in self.nurses for day in range(self.horizon) 
                          if self.schedule[nid][day] is not None)
        return (filled_slots / max(total_slots, 1)) * 100

# ==============================================================================
# 3. Portal UI
# ==============================================================================
st.set_page_config(page_title="Nurse Rostering DSS Portal", page_icon="🏥", layout="wide")

st.title("🏥 Rolling-Horizon Nurse Rostering Decision Support System")
st.markdown("""
**Decision Support Portal** for generating feasible nurse rosters with fairness, demand-uncertainty handling, 
and repairable schedules. Features include manual overrides, explainable repairs, and scenario-based evaluation.
""")

# Initialize session state
if "engine" not in st.session_state:
    st.session_state.engine = None
    st.session_state.results = None
    st.session_state.run_count = 0
    st.session_state.manual_overrides = []

# Sidebar configuration
st.sidebar.header("⚙️ System Configuration")

nurse_count = st.sidebar.slider("Number of Nurses", 5, 50, 20)
horizon_days = st.sidebar.slider("Planning Horizon (Days)", 7, 30, 14)
uncertainty_level = st.sidebar.slider("Demand Uncertainty", 0.0, 1.0, 0.2, 0.05)
absence_rate = st.sidebar.slider("Absence Rate", 0.0, 0.3, 0.05, 0.01)
optimization_objective = st.sidebar.selectbox(
    "Optimization Objective",
    ["balanced", "fairness", "skill_priority"],
    index=0
)

st.sidebar.subheader("Nurse Composition")
full_time_pct = st.sidebar.slider("Full-Time %", 0, 100, 60)
part_time_pct = st.sidebar.slider("Part-Time %", 0, 100, 30)
casual_pct = st.sidebar.slider("Casual %", 0, 100, 10)

total_pct = full_time_pct + part_time_pct + casual_pct
if total_pct > 0:
    full_time_pct = int(full_time_pct / total_pct * 100)
    part_time_pct = int(part_time_pct / total_pct * 100)
    casual_pct = 100 - full_time_pct - part_time_pct

# Generate nurses
def create_nurses(count: int) -> List[Nurse]:
    nurses = []
    names = ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Henry", 
             "Ivy", "Jack", "Kate", "Liam", "Maya", "Noah", "Olivia", "Peter", 
             "Quinn", "Rachel", "Sam", "Tina", "Uma", "Victor", "Wendy", "Xavier",
             "Yara", "Zack", "Aaron", "Bella", "Carlos", "Diana"]
    
    ft_count = int(count * full_time_pct / 100)
    pt_count = int(count * part_time_pct / 100)
    
    for i in range(count):
        name = names[i % len(names)] + f"_{i+1}"
        skill = random.randint(2, 5)
        
        if i < ft_count:
            contract = "full_time"
            max_h = 40.0
            min_h = 36.0
        elif i < ft_count + pt_count:
            contract = "part_time"
            max_h = 24.0
            min_h = 18.0
        else:
            contract = "casual"
            max_h = 16.0
            min_h = 0.0
        
        nurses.append(Nurse(
            id=f"N{i+1:03d}",
            name=name,
            skill_level=skill,
            max_hours_week=max_h,
            min_hours_week=min_h,
            contract_type=contract,
            fairness_score=random.uniform(0.3, 0.7)
        ))
    return nurses

# Run simulation
if st.sidebar.button("🚀 Generate Roster", type="primary") or st.session_state.engine is None:
    with st.spinner("Running rolling-horizon optimization with scenario analysis..."):
        nurses = create_nurses(nurse_count)
        engine = NurseRosteringEngine(nurses, horizon=horizon_days)
        results = engine.rolling_horizon_optimize(
            days_to_plan=7, 
            uncertainty=uncertainty_level,
            absence_rate=absence_rate,
            optimization_objective=optimization_objective
        )
        st.session_state.engine = engine
        st.session_state.results = results
        st.session_state.run_count += 1

engine = st.session_state.engine
results = st.session_state.results

# Main tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📅 Roster View", 
    "👩‍⚕️ Nurse Management", 
    "📊 Fairness Audit", 
    "🔧 Repairs & Explanations", 
    "📈 Performance Metrics"
])

# Tab 1: Roster View
with tab1:
    st.subheader("Generated Roster Schedule")
    
    schedule_df = engine.get_schedule_dataframe()
    
    def color_shift(val):
        if val == "Off":
            return "background-color: #f0f0f0"
        elif val == "day":
            return "background-color: #fff3cd"
        elif val == "evening":
            return "background-color: #d1e7dd"
        elif val == "night":
            return "background-color: #cfdeff"
        return ""
    
    def color_repaired(val):
        return "background-color: #ffcccc" if val == "Yes" else ""
    
    def color_absent(val):
        return "background-color: #ffcccc; color: #cc0000; font-weight: bold" if val == "Yes" else ""
    
    styled_df = (schedule_df
                .style.map(color_shift, subset=["Shift"])
                .map(color_repaired, subset=["Repaired"])
                .map(color_absent, subset=["Is Absent"]))
    st.dataframe(styled_df, use_container_width=True, height=600)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button("📥 Download Roster CSV", schedule_df.to_csv(index=False), "roster.csv")
    with col2:
        st.download_button("📥 Download Repairs Log", 
                          pd.DataFrame(results["repairs"]).to_csv(index=False) if results["repairs"] else "No repairs",
                          "repairs_log.csv")
    with col3:
        st.download_button("📥 Download Absences Log",
                          pd.DataFrame(results["absences"]).to_csv(index=False) if results["absences"] else "No absences",
                          "absences_log.csv")

# Tab 2: Nurse Management
with tab2:
    st.subheader("Manual Override & Nurse Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Assign Shift")
        nurse_id = st.selectbox("Select Nurse", [n.id for n in engine.nurses.values()], 
                               format_func=lambda x: f"{x} - {engine.nurses[x].name}")
        day = st.slider("Day", 1, horizon_days, 1) - 1
        shift_type = st.selectbox("Shift Type", ["day", "evening", "night", "None"])
        
        if st.button("Apply Override"):
            shift = None if shift_type == "None" else shift_type
            success, message = engine.apply_manual_override(nurse_id, day, shift)
            if success:
                st.success(f"Override applied: {message}")
                st.session_state.manual_overrides.append({
                    "nurse_id": nurse_id,
                    "day": day,
                    "shift": shift,
                    "timestamp": datetime.now()
                })
            else:
                st.error(f"Override failed: {message}")
    
    with col2:
        st.markdown("### Nurse Status & Name Editor")
        selected_nurse = st.selectbox("Select Nurse to View", [n.id for n in engine.nurses.values()],
                                     format_func=lambda x: f"{x} - {engine.nurses[x].name}")
        nurse = engine.nurses[selected_nurse]
        
        st.write(f"**Skill Level:** {nurse.skill_level}/5")
        st.write(f"**Contract:** {nurse.contract_type}")
        st.write(f"**Max Hours/Week:** {nurse.max_hours_week}")
        st.write(f"**Min Hours/Week:** {nurse.min_hours_week}")
        st.write(f"**Status:** {'🔴 Absent' if nurse.is_absent else '🟢 Available'}")
        if nurse.absence_reason:
            st.write(f"**Absence Reason:** {nurse.absence_reason}")
        
        with st.form("edit_nurse_name"):
            new_name = st.text_input("Edit Nurse Name", value=nurse.name)
            submitted = st.form_submit_button("Update Name")
            if submitted:
                success, message = engine.update_nurse_name(selected_nurse, new_name)
                if success:
                    st.success("Name updated successfully!")
                    st.rerun()
                else:
                    st.error(f"Failed to update name: {message}")
        
        # Show nurse's schedule
        nurse_schedule = []
        for day in range(horizon_days):
            shift = engine.schedule[selected_nurse][day]
            nurse_schedule.append({
                "Day": day + 1,
                "Shift": shift.shift_type if shift else "Off",
                "Repaired": "Yes" if shift and shift.is_repaired else "No",
                "Manual": "Yes" if shift and getattr(shift, 'manual_override', False) else "No"
            })
        st.dataframe(pd.DataFrame(nurse_schedule), use_container_width=True)

# Tab 3: Fairness Audit
with tab3:
    st.subheader("Fairness Audit Dashboard")
    
    fairness_df = engine.get_fairness_dataframe()
    
    if not fairness_df.empty:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Avg Gini Coefficient", f"{fairness_df['gini'].mean():.3f}",
                     help="0 = perfect equality, 1 = perfect inequality")
        with col2:
            st.metric("Workload Std Dev", f"{fairness_df['std'].mean():.1f} hrs",
                     help="Standard deviation of hours worked")
        with col3:
            st.metric("Underworked Total", f"{fairness_df['underworked'].sum()}",
                     help="Total nurse-days below fair workload")
        with col4:
            st.metric("Overworked Total", f"{fairness_df['overworked'].sum()}",
                     help="Total nurse-days above fair workload")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        axes[0, 0].plot(fairness_df["gini"], color="red", linewidth=2)
        axes[0, 0].set_title("Gini Coefficient Over Time")
        axes[0, 0].set_ylabel("Gini")
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axhline(y=0.3, color='r', linestyle='--', alpha=0.5, label="Fairness Threshold")
        axes[0, 0].legend()
        
        axes[0, 1].plot(fairness_df["std"], color="orange", linewidth=2)
        axes[0, 1].set_title("Workload Standard Deviation")
        axes[0, 1].set_ylabel("Hours")
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(fairness_df["underworked"], color="blue", linewidth=2, label="Underworked")
        axes[1, 0].plot(fairness_df["overworked"], color="purple", linewidth=2, label="Overworked")
        axes[1, 0].set_title("Workload Imbalance Count")
        axes[1, 0].set_ylabel("Nurses")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(fairness_df["mean"], color="green", linewidth=2)
        axes[1, 1].set_title("Average Hours Worked")
        axes[1, 1].set_ylabel("Hours")
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Fairness distribution
        st.subheader("Hours Worked Distribution")
        hours_data = []
        for nid in engine.nurses:
            total = sum(s.hours for s in engine.schedule[nid] if s)
            hours_data.append(total)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(hours_data, bins=10, color="steelblue", edgecolor="black", alpha=0.7)
        ax.axvline(np.mean(hours_data), color='red', linestyle='--', linewidth=2, label=f"Mean: {np.mean(hours_data):.1f}h")
        ax.set_xlabel("Total Hours Worked")
        ax.set_ylabel("Number of Nurses")
        ax.set_title("Distribution of Hours Worked Across Nurses")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    else:
        st.info("Run a simulation to see fairness metrics.")

# Tab 4: Repairs & Explanations
with tab4:
    st.subheader("Schedule Repair Log & Explanations")
    
    if results["repairs"]:
        repair_df = pd.DataFrame(results["repairs"])
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Repairs", len(results["repairs"]))
            st.metric("Disruption Cost", f"{results['disruption_cost']:.2f}")
        with col2:
            st.metric("Avg Repair Latency", f"{results['avg_repair_latency']:.2f} ms")
            st.metric("Absence Events", len(results["absences"]))
        
        st.dataframe(repair_df, use_container_width=True)
        
        st.subheader("Repair Timeline")
        fig, ax = plt.subplots(figsize=(10, 4))
        repair_counts = repair_df.groupby("day").size()
        ax.bar(repair_counts.index, repair_counts.values, color="coral")
        ax.set_xlabel("Day")
        ax.set_ylabel("Number of Repairs")
        ax.set_title("Schedule Repairs Over Planning Horizon")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        
        st.subheader("Repair Reasons Breakdown")
        reason_counts = repair_df["reason"].value_counts()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.pie(reason_counts.values, labels=reason_counts.index, autopct='%1.1f%%', startangle=90)
        ax.set_title("Distribution of Repair Reasons")
        st.pyplot(fig)
    else:
        st.info("No repairs were needed during this simulation run.")
    
    # Absences
    if results["absences"]:
        st.subheader("Absence Events")
        absence_df = pd.DataFrame(results["absences"])
        st.dataframe(absence_df, use_container_width=True)

# Tab 5: Performance Metrics
with tab5:
    st.subheader("System Performance Evaluation")
    
    perf = engine.get_performance_summary()
    
    if perf:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Feasibility Score", f"{perf['feasibility_score']:.1f}%")
        with col2:
            st.metric("Fairness Disparity", f"{perf['fairness_disparity']:.2f} hrs")
        with col3:
            st.metric("Scenario Feasibility", f"{perf['scenario_feasibility_rate']*100:.1f}%")
        with col4:
            st.metric("Total Disruption Cost", f"{perf['disruption_cost']:.2f}")
        
        st.subheader("Performance Radar")
        categories = ['Feasibility', 'Fairness', 'Scenario Robustness', 'Repair Efficiency', 'Coverage']
        values = [
            perf['feasibility_score'] / 100,
            max(0, 1 - perf['fairness_disparity'] / 20),
            perf['scenario_feasibility_rate'],
            max(0, 1 - perf['avg_repair_latency_ms'] / 100),
            max(0, 1 - perf['disruption_cost'] / 50)
        ]
        values = [max(0, min(1, v)) for v in values]
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        ax.plot(angles, values, 'o-', linewidth=2, color="steelblue")
        ax.fill(angles, values, alpha=0.25, color="steelblue")
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title("System Performance Radar", pad=20)
        ax.grid(True)
        st.pyplot(fig)
        
        st.subheader("Demand vs Coverage")
        demand_data = []
        for entry in engine.demand_history:
            day = entry["day"]
            for shift_type, count in entry["demand"].items():
                demand_data.append({
                    "Day": day + 1,
                    "Shift": shift_type,
                    "Required": count
                })
        
        if demand_data:
            demand_df = pd.DataFrame(demand_data)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            for shift in ["day", "evening", "night"]:
                subset = demand_df[demand_df["Shift"] == shift]
                ax.plot(subset["Day"], subset["Required"], marker="o", label=f"{shift} demand", linewidth=2)
            
            ax.set_xlabel("Day")
            ax.set_ylabel("Required Nurses")
            ax.set_title("Demand Over Planning Horizon")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
    else:
        st.info("Run a simulation to see performance metrics.")

st.divider()
st.caption("Rolling-Horizon Nurse Rostering DSS — Fairness, Uncertainty & Repairable Schedules")
