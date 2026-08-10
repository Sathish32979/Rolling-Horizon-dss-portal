import streamlit as st
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt

# ==============================================================================
# 1. Core Mathematical Engine (Algebraically Total Inner-Product)
# ==============================================================================
def total_vdot(a, b, identity=0):
    """
    Computes an algebraically total inner-product reduction (vdot).
    Guarantees returning an additive identity element (e.g., 0, 0.0, or []) 
    instead of None or raising errors when evaluated on empty object arrays.
    """
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    
    # 1. Dimension & Shape Validation
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"Shape mismatch: Vector A shape {a_arr.shape} != Vector B shape {b_arr.shape}")
        
    # 2. Total Reduction Handling for Empty Collections (Size 0)
    if a_arr.size == 0 and b_arr.size == 0:
        return identity
        
    # 3. Standard Reduction for Non-Empty Vectors
    try:
        res = np.vdot(a_arr, b_arr)
        # Catch edge-cases where NumPy object operations evaluate to None
        if res is None:
            return identity
        return res
    except Exception as e:
        raise RuntimeError(f"Inner-product computation failed: {str(e)}")

# ==============================================================================
# 2. UI Configuration & Header
# ==============================================================================
st.set_page_config(
    page_title="Algebraically Total Inner-Product Engine",
    page_icon="🧮",
    layout="wide"
)

st.title("🧮 Algebraically Total Inner-Product Engine")
st.markdown("""
Standard `numpy.vdot()` exhibits non-total behavior for **empty `dtype=object` arrays**, returning `None` instead of a mathematical additive identity.
This breaks generic numerical chains ($\sum_{i=1}^{0} a_i \bar{b}_i = 0$). This application provides a **guaranteed total inner-product reduction** that preserves algebraic identity laws.
""")

st.sidebar.header("⚙️ Reduction Settings")
identity_option = st.sidebar.selectbox(
    "Empty Reduction Output (Identity)",
    options=["Integer Identity (0)", "Float Identity (0.0)", "Empty Object Array ([])"],
    index=0
)

identity_map = {
    "Integer Identity (0)": 0,
    "Float Identity (0.0)": 0.0,
    "Empty Object Array ([])": np.array([], dtype=object)
}
selected_identity = identity_map[identity_option]

# ==============================================================================
# 3. Interactive Vector Reduction Playground
# ==============================================================================
st.header("1. Interactive Reduction Playground")
st.caption("Test custom vector inputs across various dtypes to compare standard vs. total reduction behavior.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Vector A")
    dtype_a = st.selectbox("Data Type (A)", ["object", "int64", "float64", "complex128"], key="dt_a")
    input_a = st.text_input("Elements (comma-separated, leave empty for empty array)", "", key="in_a")

with col2:
    st.subheader("Vector B")
    dtype_b = st.selectbox("Data Type (B)", ["object", "int64", "float64", "complex128"], key="dt_b")
    input_b = st.text_input("Elements (comma-separated, leave empty for empty array)", "", key="in_b")

def parse_vector_input(raw_str, dtype_str):
    if not raw_str.strip():
        return np.array([], dtype=dtype_str)
    
    tokens = [x.strip() for x in raw_str.split(",") if x.strip()]
    if dtype_str == "int64":
        return np.array([int(x) for x in tokens], dtype=np.int64)
    elif dtype_str == "float64":
        return np.array([float(x) for x in tokens], dtype=np.float64)
    elif dtype_str == "complex128":
        return np.array([complex(x) for x in tokens], dtype=np.complex128)
    else:
        return np.array(tokens, dtype=object)

if st.button("Compute Inner Product", type="primary"):
    try:
        vec_a = parse_vector_input(input_a, dtype_a)
        vec_b = parse_vector_input(input_b, dtype_b)
        
        # Standard numpy.vdot evaluation
        try:
            orig_res = np.vdot(vec_a, vec_b)
        except Exception as e:
            orig_res = f"Raised Exception ({type(e).__name__})"
            
        # Total reduction evaluation
        total_res = total_vdot(vec_a, vec_b, identity=selected_identity)
        
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.error(f"**Standard `numpy.vdot`:**\n- Value: `{orig_res}`\n- Output Type: `{type(orig_res).__name__}`")
        with res_col2:
            st.success(f"**Total Reduction Engine:**\n- Value: `{total_res}`\n- Output Type: `{type(total_res).__name__}`")
            
    except Exception as ex:
        st.error(f"Input Error: {str(ex)}")

# ==============================================================================
# 4. Automated Verification Matrix
# ==============================================================================
st.divider()
st.header("2. Edge-Case Automated Test Suite")
st.caption("Verifies totality across empty arrays, non-empty object vectors, and complex numeric types.")

if st.button("Run Verification Suite"):
    test_cases = [
        ("Empty Object Arrays", np.array([], dtype=object), np.array([], dtype=object)),
        ("Empty Integer Arrays", np.array([], dtype=int), np.array([], dtype=int)),
        ("Empty Float Arrays", np.array([], dtype=float), np.array([], dtype=float)),
        ("Standard Integer Vectors", np.array([1, 2, 3]), np.array([4, 5, 6])),
        ("Complex Conjugate Vectors", np.array([1+2j, 3+4j]), np.array([5+6j, 7+8j])),
    ]
    
    suite_data = []
    for case_name, vec1, vec2 in test_cases:
        try:
            std_val = np.vdot(vec1, vec2)
        except Exception as err:
            std_val = f"Error: {type(err).__name__}"
            
        tot_val = total_vdot(vec1, vec2, identity=selected_identity)
        
        is_total = tot_val is not None and not isinstance(tot_val, str)
        
        suite_data.append({
            "Test Description": case_name,
            "Array Shape": str(vec1.shape),
            "dtype": str(vec1.dtype),
            "Standard vdot Result": str(std_val),
            "Total Engine Result": str(tot_val),
            "Totality Preserved": "✅ PASS" if is_total else "❌ FAIL"
        })
        
    st.dataframe(pd.DataFrame(suite_data), use_container_width=True)

# ==============================================================================
# 5. Performance Benchmarking
# ==============================================================================
st.divider()
st.header("3. Performance & Overhead Benchmarking")
st.caption("Measures function call overhead incurred by the algebraic totality wrapper on dense numeric data.")

array_size = st.slider("Vector Size for Benchmark", min_value=1000, max_value=500000, value=100000, step=10000)

if st.button("Run Performance Benchmark"):
    a_rand = np.random.rand(array_size)
    b_rand = np.random.rand(array_size)
    
    iterations = 100
    
    # Time standard NumPy vdot
    t0 = time.perf_counter()
    for _ in range(iterations):
        _ = np.vdot(a_rand, b_rand)
    t1 = time.perf_counter()
    avg_std = ((t1 - t0) / iterations) * 1000
    
    # Time Total vdot engine
    t0 = time.perf_counter()
    for _ in range(iterations):
        _ = total_vdot(a_rand, b_rand)
    t1 = time.perf_counter()
    avg_tot = ((t1 - t0) / iterations) * 1000
    
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(["Standard vdot", "Total Engine vdot"], [avg_std, avg_tot], color=["#ef4444", "#10b981"])
    ax.set_ylabel("Execution Time (ms)")
    ax.set_title(f"Average Reduction Time ({array_size:,} elements)")
    
    st.pyplot(fig)
    st.info(f"Wrapper overhead per operation: **{(avg_tot - avg_std) * 1000:.2f} microseconds**.")
