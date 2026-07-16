from msloc import config


def test_simple_yaml_fallback_parses_project_style_mapping(tmp_path, monkeypatch):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        '''
data_root: ".."  # relative root
sequence:
  id: "00"
imu_lidar:
  max_points_per_cloud: 4096
  forward_torch: false
  analytical_rmse_low: 0.3
output:
  pred_txt: "outputs/kitti_00_pred.txt"
'''.lstrip(),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "yaml", None)

    cfg = config.load_yaml_config(cfg_path)

    assert cfg["data_root"] == ".."
    assert cfg["sequence"]["id"] == "00"
    assert cfg["imu_lidar"]["max_points_per_cloud"] == 4096
    assert cfg["imu_lidar"]["forward_torch"] is False
    assert cfg["imu_lidar"]["analytical_rmse_low"] == 0.3
