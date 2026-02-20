from bing_images import bing

bing.download_images("сало",
                      100,
                      output_dir="./images/salo",
                      pool_size=10,
                      file_type="jpg",
                      force_replace=False)