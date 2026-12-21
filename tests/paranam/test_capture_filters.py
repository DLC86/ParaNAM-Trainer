from paranam.capture_filters import matches_control


def test_numeric_and_switch_filter():
    params = {"Gain": 5.000001, "Mode": "Crunch"}
    assert matches_control(params, "Gain", "=", "5")
    assert matches_control(params, "Gain", ">", "4,5")
    assert not matches_control(params, "Gain", "<", "4")
    assert matches_control(params, "Mode", "=", "Crunch")
    assert not matches_control(params, "Mode", ">", "Crunch")
    assert not matches_control(params, "Tone", "=", "5")
    assert matches_control(params, None, "=", "5")
