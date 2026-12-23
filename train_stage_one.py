from config import parse_training_config


if __name__ == "__main__":
    config = parse_training_config(stage=1)
    from trainer import train

    train(config)
