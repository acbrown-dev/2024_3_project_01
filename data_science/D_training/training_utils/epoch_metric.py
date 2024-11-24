from abc import ABC, abstractmethod


class EpochMetric(ABC):
    '''
    We have many metrics that we want to calculate over the course of training. This class ensures we use a common interface for all of them.
    
    '''
    def __init__(self):
        self.history = []

    @property
    @abstractmethod
    def value(self):
        pass

    def update(self, *args, **kwargs):
        self._update(*args, **kwargs)
        self.history.append(self.value)

    @abstractmethod
    def _update(self, *args, **kwargs):
        pass
        
    @abstractmethod
    def is_better_than(self, other_metric):
        pass


class EpochSummary(ABC):
    '''
    To be returned by the validate function. Contains all the metrics we want to track.
    '''


    @abstractmethod
    def update(self):
        pass

    
    @abstractmethod
    def __str__(self):
        pass


    def __repr__(self):
        return self.__str__()
    
    def as_dict(self):
        return {k: v.value for k, v in self.__dict__.items() if isinstance(v, EpochMetric)}
    
    def __iter__(self):
        return iter([v for v in self.__dict__.values() if isinstance(v, EpochMetric)])
    