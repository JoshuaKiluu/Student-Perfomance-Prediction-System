CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 35%, #2563eb 70%, #7c3aed 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 40px rgba(37, 99, 235, 0.25);
        animation: fadeSlide 0.7s ease-out;
    }
    @keyframes fadeSlide {
        from { opacity: 0; transform: translateY(-12px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .metric-card {
        background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.25rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        animation: popIn 0.5s ease backwards;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    }
    @keyframes popIn {
        from { opacity: 0; transform: scale(0.95); }
        to { opacity: 1; transform: scale(1); }
    }
    .grade-pill {
        display: inline-block;
        padding: 0.6rem 2rem;
        border-radius: 999px;
        font-size: 2rem;
        font-weight: 700;
        color: white;
        animation: pulse 1.2s ease infinite;
    }
    @keyframes pulse {
        0%, 100% { box-shadow: 0 0 0 0 rgba(37, 99, 235, 0.4); }
        50% { box-shadow: 0 0 0 12px rgba(37, 99, 235, 0); }
    }
    .sidebar-brand {
        font-weight: 700;
        color: #1e3a5f;
        font-size: 1.1rem;
    }
</style>
"""

GRADE_COLORS = {
    "A": "#059669",
    "B": "#2563eb",
    "C": "#d97706",
    "D": "#dc2626",
    "F": "#7f1d1d",
}
